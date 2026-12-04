"""
CMLP time-series metrics for ARD products.

Computes per-acquisition short-term coherence and phase products against a
rolling reference stack and maintains stable references for drift correction.
"""

from typing import cast

import numpy as np
import xarray as xr
from cop_ard_core.cmlp import calculate_stable_dates, get_current_reference, update_drift, update_recursive_reference
from cop_ard_core.logger import logger, timeit
from cop_ard_core.utils import get_normalized_interf

from cop_ard_app.computation import map
from cop_ard_app.io import Path, get_storage_options, normpath, read, save_empty_dataset, write
from cop_ard_app.utils import sanitize_coordinates, slice_and_drop_coordinates

SHORT_DIMS = ["polarization", "azimuth_time", "slant_range_time"]
DIMS = ["polarization", "acquisition_date", "azimuth_time", "slant_range_time"]
LONG_DIMS = ["polarization", "past_reference_date", "azimuth_time", "slant_range_time"]


@timeit
def stack_cmlp(
    slcs: xr.DataTree,
    posting: dict,
    working_directory: str,
    reference_database_path: Path,
    memory_param: float = 0.95,
    coherence_threshold: float = 0.1,
    stable_interval_days: int = 365,
    max_past_stable_history: int = 100,
    enable_dask: bool = True,
    save_metrics: bool = True,
    reference_id: str | None = None,
    **kwargs,
):
    """
    Compute the CMLP time-series products for a whole SLC stack.

    Builds the per-burst arguments from the SLC DataTree, maps
    :func:`single_cmlp` across them to compute per-acquisition coherence and
    phase products, and reassembles the results into three DataTrees: the
    CMLP products (one node per acquisition date), the current reference and
    the stable references. An empty placeholder is created for the stable
    references when none are produced, so that output expectations stay
    consistent.

    Parameters
    ----------
    slcs : xr.DataTree
        SLC DataTree with the coregistration measurements stack to process.
    posting : dict
        Posting factors per spatial dimension (multilook is 2 * posting).
    working_directory : str
        Root directory where the product stores are read and written.
    memory_param : float, optional
        Memory factor for the recursive reference update. Defaults to 0.95.
    coherence_threshold : float, optional
        Minimum coherence for drift-correction pixel selection. Defaults to 0.1.
    stable_interval_days : int, optional
        Interval [days] between stable reference acquisitions. Defaults to 365.
    max_past_stable_history : int, optional
        Maximum number of past stable references kept. Defaults to 100.
    reference_database_path : Path or None, optional
        Location of the persistent current/stable reference stores.
    enable_dask : bool, optional
        Whether to use Dask for the computation. Defaults to True.
    save_metrics : bool, optional
        Whether to persist the coherence/phase metrics. Defaults to True.
    reference_id : str or None, optional
        Identifier of the reference acquisition, mandatory in single-slice
        mode. Defaults to None.
    **kwargs : dict
        Extra storage options passed through to the workers.

    Returns
    -------
    tuple[xr.DataTree, xr.DataTree, xr.DataTree]
        The CMLP product tree, the current reference tree and the stable
        reference tree.
    """
    multiburst = "bursts" in slcs
    args = []
    for k, v in (slcs.bursts if multiburst else {"data": slcs}).items():
        slc = v.coreg.measurements.cstack
        a = (k, slc)
        args.append(a)

    # Transpose the list of tuples for the map function.
    args = list(zip(*args))

    if multiburst:
        results = cast(
            list,
            map(
                single_cmlp,
                args,
                kwargs=dict(
                    reference_database_path=reference_database_path,
                    posting=posting,
                    multiburst=multiburst,
                    working_directory=working_directory,
                    memory_param=memory_param,
                    coherence_threshold=coherence_threshold,
                    stable_interval_days=stable_interval_days,
                    max_past_stable_history=max_past_stable_history,
                    save_metrics=save_metrics,
                    reference_id=reference_id,
                    **kwargs,
                ),
                enable_dask=enable_dask,
            ),
        )
    else:
        results = [
            single_cmlp(
                burst_id=args[0][0],
                cstack=args[1][0],
                reference_database_path=reference_database_path,
                posting=posting,
                multiburst=multiburst,
                working_directory=working_directory,
                memory_param=memory_param,
                coherence_threshold=coherence_threshold,
                stable_interval_days=stable_interval_days,
                max_past_stable_history=max_past_stable_history,
                save_metrics=save_metrics,
                reference_id=reference_id,
                **kwargs,
            )
        ]

    # --- Assemble Results ---
    cmlp_tree = xr.DataTree()
    current_reference_tree = xr.DataTree()
    stable_references_tree = xr.DataTree()

    # Reconstruct the DataTree from the list of results returned by the workers
    for burst_id, cmlp, c_ref, s_ref in results:
        multiburst_layer = f"bursts/{burst_id}/" if multiburst else ""
        # Unpack dates and datasets
        for date, ds in cmlp:
            if ds is not None:
                cmlp_tree[f"{multiburst_layer}cmlp/{date}"] = ds

        current_reference_tree[f"{multiburst_layer}measurements/cstack"] = c_ref

        if s_ref is not None:
            stable_references_tree[f"{multiburst_layer}measurements/cstack"] = s_ref

    if not stable_references_tree.children:
        logger.warning("No stable references generated. Creating an empty placeholder for EOPF I/O.")
        stable_references_tree["status"] = xr.Dataset(
            attrs={"is_empty": True, "reason": "No valid stable references found in this run."}
        )
    return (cmlp_tree, current_reference_tree, stable_references_tree)


def single_cmlp(
    burst_id: str,
    cstack: xr.DataArray,
    reference_database_path: Path,
    posting: dict,
    multiburst: bool,
    working_directory: str,
    memory_param: float = 0.95,
    coherence_threshold: float = 0.1,
    stable_interval_days: int = 365,
    max_past_stable_history: int = 100,
    save_metrics: bool = True,
    reference_id: str | None = None,
    **kwargs,
):
    """
    Compute the CMLP products and update the reference states for one burst.

    Loads any previously stored current and stable references from the
    reference database, computes the stable reference acquisition dates,
    initializes the output Zarr stores and then iterates over the
    acquisitions: for each date it computes the normalized interferogram
    against the rolling reference (short-term coherence and phase), updates
    the recursive reference with the memory factor, refreshes the stable
    reference at stable dates and applies a long-term drift correction
    estimated against the stable reference history. The resulting current
    reference is persisted back to the reference database.

    Parameters
    ----------
    burst_id : str
        Identifier of the burst being processed (ignored in single-slice mode).
    cstack : xr.DataArray
        Coregistration complex stack for this burst.
    reference_database_path : Path
        Location of the persistent current/stable reference stores.
    posting : dict
        Posting factors per spatial dimension (multilook is 2 * posting).
    multiburst : bool
        Whether the data are organized as a mosaic of bursts.
    working_directory : str
        Root directory where the product stores are read and written.
    memory_param : float, optional
        Memory factor for the recursive reference update. Defaults to 0.95.
    coherence_threshold : float, optional
        Minimum coherence for drift-correction pixel selection. Defaults to 0.1.
    stable_interval_days : int, optional
        Interval [days] between stable reference acquisitions. Defaults to 365.
    max_past_stable_history : int, optional
        Maximum number of past stable references kept. Defaults to 100.
    save_metrics : bool, optional
        Whether to persist the coherence/phase metrics. Defaults to True.
    reference_id : str or None, optional
        Identifier of the reference acquisition, mandatory in single-slice
        mode. Defaults to None.
    **kwargs : dict
        Extra storage options used for reading and writing datasets.

    Returns
    -------
    tuple[str, list, xr.DataArray, xr.DataArray | None]
        The burst identifier, a list of ``(date, dataset)`` pairs with the
        per-acquisition CMLP products (or ``None`` entries when
        ``save_metrics`` is False), the final current reference and the
        updated stable reference history with previously existing entries
        removed, if any.

    Raises
    ------
    ValueError
        If the ``posting`` keys do not match the expected spatial dimensions,
        or if ``multiburst`` is False and no ``reference_id`` is given.
    """
    # 1. Setup paths and validation
    expected = set(DIMS[2:])
    if set(posting) != expected:
        raise ValueError(f"Wrong keys: {set(posting)}. Expected {expected}")
    if (not multiburst) and (reference_id is None):
        raise ValueError("In single burst case, the reference_id is mandatory")

    path = f"bursts/{burst_id}" if multiburst else f"data/{reference_id}"
    last_reference_path = reference_database_path.append(f"{path}/current_reference")
    stable_reference_path = reference_database_path.append(f"{path}/stable_reference")
    data_path = normpath(f"{working_directory}/{path}")

    # 2. Prepare Data (Slicing, Padding, Chunking)
    # Build date -> acquisition_id mapping before _prepare_cstack drops non-DIMS coords
    date_to_id: dict[str, str] = {
        str(d): str(acq_id)
        for d, acq_id in zip(
            np.atleast_1d(cstack.acquisition_date.values),
            np.atleast_1d(cstack.acquisition_id.values),
        )
    }

    cstack_sel, chunks = _prepare_cstack(cstack)
    acquisition_dates = cstack_sel.acquisition_date.values
    acquisition_ids = cstack_sel.acquisition_id.values

    # Handle inputs for resumption (apply same slicing to inputs)
    last_reference, starting_date, current_reference_ids = _load_current_reference(last_reference_path)
    stable_reference, past_reference_dates, stable_date_to_id = _load_stable_references(stable_reference_path)
    # 3. Calculate Date Milestones
    stable_reference_dates = calculate_stable_dates(
        acquisition_dates,
        stable_interval_days,
        stable_reference,
        starting_date,
    )
    # 4. Initialize Output Stores
    _initialize_cmlp_zarr_stores(
        data_path,
        cstack,
        acquisition_dates,
        acquisition_ids,
        stable_reference_dates,
        posting,
        chunks,
        save_metrics,
        kwargs,
    )

    # 5. Get Starting State
    current_reference, _ = get_current_reference(cstack_sel, last_reference, stable_reference)
    current_reference = current_reference.drop_vars({k for k in current_reference.coords if k not in SHORT_DIMS})

    for date_idx, date in enumerate(cstack_sel.acquisition_date.values):
        slc = cstack_sel.sel(acquisition_date=date).fillna(0j)
        normalized_interf = _compute_and_save_interferogram(
            target_slc=slc,
            reference_slc=current_reference,
            posting=posting,
            output_path=f"{data_path}/cmlp/{date}",
            compute_phase=True,
            name="short_term_coh",
            save_metrics=save_metrics,
        )
        # Step 2: Update the Reference State
        current_reference = (
            update_recursive_reference(
                slc=slc,
                current_reference=current_reference,
                normalized_interf=normalized_interf,
                memory_param=memory_param,
            )
            .compute()
            .chunk(chunks)
        )
        if date in stable_reference_dates:
            stable_date_to_id[str(date)] = date_to_id[str(date)]
            stable_reference = _update_stable_reference(
                current_reference=current_reference,
                date=date,
                data_path=data_path,
                chunks=chunks,
                initial_stable_reference=stable_reference,
            )

        if stable_reference is not None:
            stable_reference = stable_reference.sortby("acquisition_date").isel(
                acquisition_date=slice(-max_past_stable_history, None)
            )

            current_reference = (
                _correct_drift(
                    stable_reference=stable_reference,
                    current_reference=current_reference,
                    posting=posting,
                    coherence_threshold=coherence_threshold,
                    shape=normalized_interf.shape,
                    output_path=f"{data_path}/cmlp/{date}",
                    save_metrics=save_metrics,
                )
                .compute()
                .chunk(chunks)
            )

        # Record intermediate acquisition IDs regardless of whether stable references exist
        if date_idx < cstack_sel.acquisition_date.size - 1:
            acq_id_str = date_to_id[str(date)]
            if acq_id_str not in current_reference_ids:
                current_reference_ids.append(acq_id_str)

    # Capture all stable reference IDs used during drift correction before filtering out existing ones
    used_stable_reference_ids: list[str] = []
    if stable_reference is not None:
        used_stable_reference_ids = [
            stable_date_to_id.get(str(d), str(d)) for d in stable_reference.acquisition_date.values
        ]

    current_reference = current_reference.assign_coords({"acquisition_date": date})
    current_reference.attrs["processing_history"] = {
        "current_reference": current_reference_ids,
        "stable_reference": used_stable_reference_ids,
        "last_acquisition_id": date_to_id[str(date)],
    }
    current_reference = write(
        current_reference, f"{data_path}/current_reference", storage_options=get_storage_options(kwargs)
    )
    cmlp = []

    for date in cstack_sel.acquisition_date.values:
        c = (
            read(f"{data_path}/cmlp/{date}", as_type="xr.Dataset", storage_options=get_storage_options(kwargs))
            if save_metrics
            else None
        )
        cmlp.append((date, c))

    if (stable_reference is not None) and (past_reference_dates is not None):
        valid_dates = [d for d in past_reference_dates if d in stable_reference.acquisition_date.values]

        if len(valid_dates) == len(stable_reference.acquisition_date):
            stable_reference = None
        elif valid_dates:
            stable_reference = stable_reference.drop_sel(acquisition_date=valid_dates)

    # Attach acquisition_id coordinate so it is persisted when saving new stable references to REFDB
    if stable_reference is not None:
        stable_ids = [stable_date_to_id.get(str(d), str(d)) for d in stable_reference.acquisition_date.values]
        stable_reference = stable_reference.assign_coords(acquisition_id=("acquisition_date", stable_ids))

    return (
        burst_id,
        cmlp,
        current_reference,
        stable_reference,
    )


def _load_current_reference(last_reference_path: Path) -> tuple[xr.DataArray | None, str | None, list[str]]:
    """Load the persisted current reference and its acquisition history if present."""
    if not last_reference_path.exists():
        logger.warning(f"Current reference not found at {last_reference_path.path}. Starting from scratch.")
        return None, None, []

    try:
        ds = read(
            last_reference_path.path,
            as_type="xr.Dataset",
            storage_options=last_reference_path.storage_options,
        )
        cstack_ref = ds["cstack"]
        ref_history = cstack_ref.attrs.get("processing_history", {})
        current_reference_ids = [str(x) for x in ref_history.get("current_reference", [])]

        last_acq_id = ref_history.get("last_acquisition_id")
        if last_acq_id is None:
            # Fallback for legacy current_reference stores without last_acquisition_id
            last_acq = cstack_ref.acquisition_date.values
            last_acq_id = str(last_acq.item() if np.ndim(last_acq) == 0 else last_acq[0])
        else:
            last_acq_id = str(last_acq_id)

        if last_acq_id not in current_reference_ids:
            current_reference_ids.append(last_acq_id)

        last_reference = slice_and_drop_coordinates(cstack_ref, dimension_coordinates_to_keep=DIMS)
        starting_date = last_reference.attrs["starting_date"]
        return last_reference, starting_date, current_reference_ids
    except Exception as e:
        raise ValueError(f"Failed to load current reference at {last_reference_path.path}: {e}") from e


def _load_stable_references(
    stable_reference_path: Path,
) -> tuple[xr.DataArray | None, np.ndarray | None, dict[str, str]]:
    """Load all persisted stable references and map their dates to acquisition IDs."""
    if not stable_reference_path.exists():
        logger.warning(f"Stable reference not found at {stable_reference_path.path}. Starting from scratch.")
        return None, None, {}

    try:
        datasets = [
            read(f.path, as_type="xr.Dataset", storage_options=f.storage_options)["cstack"]
            for f in stable_reference_path.glob("*")
        ]
        if not datasets:
            raise ValueError(f"No stable reference files found in {stable_reference_path.path}")

        stable_date_to_id: dict[str, str] = {}
        cleaned_datasets = []
        for d_arr in datasets:
            d_date = str(np.asarray(d_arr.acquisition_date.values).flat[0])
            if "acquisition_id" in d_arr.coords:
                d_id = str(np.asarray(d_arr.acquisition_id.values).flat[0])
            else:
                d_id = str(d_arr.attrs.get("acquisition_id", d_date))
            stable_date_to_id[d_date] = d_id
            cleaned_datasets.append(slice_and_drop_coordinates(d_arr, dimension_coordinates_to_keep=DIMS))

        stable_reference = xr.concat(cleaned_datasets, dim="acquisition_date")
        past_reference_dates = stable_reference["acquisition_date"].values
        return stable_reference, past_reference_dates, stable_date_to_id
    except Exception as e:
        raise ValueError(f"Failed to load stable references from {stable_reference_path.path}: {e}") from e


def _prepare_cstack(cstack: xr.DataArray) -> tuple[xr.DataArray, dict]:
    """
    Slices and chunks the input stack to align with the rolling window output.

    Parameters
    ----------
    cstack : xr.DataArray
        The input complex stack.
    posting : dict
        Posting factors (multilook is assumed to be 2 * posting).

    Returns
    -------
    cstack_sel : xr.DataArray
        The sliced and sorted data array.
    slices : dict
        The slice objects used for cropping.
    pad : dict
        Padding required to restore original size.
    chunks : dict
        Chunk sizes for dask arrays.
    """

    chunks = {k: v[0] for k, v in cstack.chunksizes.items() if k in SHORT_DIMS}
    cstack_sel = cstack.drop_vars([k for k in cstack.coords if k not in DIMS]).sortby("acquisition_date")
    cstack_sel = cast(xr.DataArray, sanitize_coordinates(cstack_sel))

    return cstack_sel, chunks


def _initialize_cmlp_zarr_stores(
    data_path: str,
    cstack: xr.DataArray,
    acquisition_dates: np.ndarray,
    acquisition_ids: np.ndarray,
    stable_reference_dates: np.ndarray,
    posting: dict,
    chunks: dict,
    save_metrics: bool,
    kwargs: dict,
) -> None:
    """
    Creates empty Zarr/NetCDF stores on disk for the results.

    Parameters
    ----------
    data_path : str
        Base directory for output.
    cstack_sel : xr.DataArray
        The prepared input stack.
    stable_reference_dates : np.ndarray
        Dates for the stable reference store.
    acquisition_date_offset : int
        Offset index for long-term storage.
    multilook : dict
        Multilook factors.
    dims : tuple
        Dimensions of the data.
    chunks : dict
        Chunk configuration.
    kwargs : dict
        Additional arguments for storage options.

    Returns
    -------
    y : np.ndarray
        Indices for upsampling azimuth.
    x : np.ndarray
        Indices for upsampling range.
    """
    multilook = {k: v * 2 for k, v in posting.items()}
    slices = {k: slice(v - 1, None, posting[k]) for k, v in multilook.items()}

    storage_opts = get_storage_options(kwargs)

    # 1. Initialize Stable Reference Store
    coords_stable = {k: v.values for k, v in cstack.coords.items() if k in SHORT_DIMS}
    # Define shape for stable ref
    shape_stable = [coords_stable[i].size for i in SHORT_DIMS]
    for date in stable_reference_dates:
        coords_stable["acquisition_date"] = date
        save_empty_dataset(
            data_vars=["cstack"],
            dims={"cstack": SHORT_DIMS},
            coords=coords_stable,
            shape={"cstack": shape_stable},
            chunks=chunks,
            dtype={"cstack": "complex64"},
            skip_read=True,
            data_path=f"{data_path}/stable_reference/{date}",
            storage_options=storage_opts,
        )

    # 2. Initialize Short/Long Term Stores
    if save_metrics:
        coords_rolling = {}
        for k, v in multilook.items():
            coord = cstack[k]
            is_datetime = np.issubdtype(coord.dtype, np.datetime64)
            if is_datetime:
                ref_time = coord.values[0]
                coord_num = (coord - ref_time).astype(float)
            else:
                coord_num = coord
            centered_coord = coord_num.rolling({k: v}).mean()
            if is_datetime:
                centered_coord = ref_time + centered_coord.astype("timedelta64[ns]")
            coords_rolling[k] = centered_coord.isel({k: slices[k]})

        coords_rolling["polarization"] = cstack.polarization.values

        for date, date_id in zip(acquisition_dates, acquisition_ids):
            data_vars = ["phase", "short_term_coh"]
            dims_coarse = {k: SHORT_DIMS for k in data_vars}
            s0 = [coords_rolling[i].size for i in SHORT_DIMS]
            shape_coarse = {k: s0 for k in data_vars}
            ch = chunks.copy()
            coords_rolling["acquisition_date"] = date
            coords_rolling["acquisition_id"] = date_id

            sd = stable_reference_dates.astype("datetime64[ns]")
            d = np.datetime64(date, "ns")
            (ind,) = np.where(sd <= d)
            if ind.size != 0:
                data_vars.append("long_term_coh")
                dims_coarse["long_term_coh"] = LONG_DIMS
                coords_rolling["past_reference_date"] = stable_reference_dates[ind]
                shape_coarse["long_term_coh"] = [coords_rolling[i].size for i in LONG_DIMS]
                ch["past_reference_date"] = 1
            save_empty_dataset(
                data_vars=data_vars,
                dims=dims_coarse,
                coords=coords_rolling,
                shape=shape_coarse,
                chunks=ch,
                dtype={k: "float32" for k in data_vars},
                skip_read=True,
                data_path=f"{data_path}/cmlp/{date}",
                storage_options=storage_opts,
            )


def _compute_and_save_interferogram(
    target_slc: xr.DataArray,
    reference_slc: xr.DataArray,
    posting: dict,
    output_path: str,
    compute_phase: bool,
    name: str,
    save_metrics: bool,
) -> np.ndarray:
    """
    Computes a normalized interferogram between a target and reference,
    extracts coherence and phase, and writes the result to a Zarr store.

    Parameters
    ----------
    target_slc : xr.DataArray
        The 'slave' image (e.g., current date or oldest stable reference).
    reference_slc : xr.DataArray
        The 'master' image (e.g., current running reference).
    multilook : dict
        Multilook factors.
    output_path : str
        Full path to the output Zarr store (e.g., ".../long_term_cmlc").
    region_slice : slice
        The slice object defining where to write in the 'acquisition_date' dimension.
    dims : tuple
        Dimensions for the output dataset (e.g., ('polarization', 'acquisition_date', ...)).

    Returns
    -------
    xr.DataArray
        The computed normalized interferogram (complex).
    """
    # 1. Compute Normalized Interferogram
    normalized_interf = get_normalized_interf(target_slc, reference_slc, posting).values
    # 2. Extract Statistics
    if save_metrics:
        data = {}
        data[name] = (SHORT_DIMS, np.abs(normalized_interf))
        if compute_phase:
            data["phase"] = (SHORT_DIMS, np.angle(normalized_interf))
        ds = xr.Dataset(data)

        # 3. Write to Disk
        write(
            ds,
            output_path,
            mode="r+",
            skip_read=True,
            consolidated=False,
        )

    return normalized_interf


def _update_stable_reference(
    current_reference: xr.DataArray,
    date: np.datetime64,
    data_path: str,
    chunks: dict,
    initial_stable_reference: xr.DataArray | None,
) -> xr.DataArray:
    """
    Updates the stable reference store with the current reference state
    and returns the updated stable stack history.

    Parameters
    ----------
    current_reference : xr.DataArray
        The current running reference to be saved.
    date : np.datetime64
        The current acquisition date (must be present in stable_reference_dates).
    data_path : str
        Base path for data storage.
    pad : dict
        Padding to restore original dimensions.
    chunks : dict
        Chunk sizes for dask.
    dims : tuple
        Dimension order (e.g., polarization, acquisition_date, ...).
    slices : dict
        Slicing to remove padding when reading back.
    initial_stable_reference : xr.DataArray | None
        The stable reference passed at the start of the function (historical data).

    Returns
    -------
    xr.DataArray
        The updated stable stack containing history up to the current date.
    """
    # 2. Prepare the dataset (Pad -> Chunk -> Expand -> Transpose -> Dataset)
    ds = current_reference.chunk(chunks).to_dataset(name="cstack")
    # 3. Write to the specific slot
    new_stable_reference = cast(
        xr.Dataset,
        write(
            ds,
            f"{data_path}/stable_reference/{date}",
            mode="r+",
            skip_read=False,
            consolidated=False,
            region={k: slice(None) for k in SHORT_DIMS},
        ),
    ).cstack.expand_dims("acquisition_date")
    # 4. Reload the updated history from disk
    # We read up to the current index (idx + 1) to get the 'new' history
    # We apply the 'slices' to remove the padding we just added (if any)
    # 5. Concatenate with historical reference (if it exists)
    if initial_stable_reference is not None:
        new_stable_reference = xr.concat([initial_stable_reference, new_stable_reference], dim="acquisition_date")

    return new_stable_reference


def _correct_drift(
    stable_reference: xr.DataArray,
    current_reference: xr.DataArray,
    posting: dict,
    coherence_threshold: float,
    shape: tuple,
    output_path: str,
    save_metrics: bool,
) -> xr.DataArray:
    """
    Estimates and applies long-term drift correction using historical stable references.

    Parameters
    ----------
    stable_cstack : xr.DataArray
        Stack of past stable references (sorted by date).
    current_reference : xr.DataArray
        The current running reference to be corrected.
    multilook : dict
        Multilook factors.
    coherence_threshold : float
        Minimum coherence required to consider a pixel reliable for drift estimation.
    y : np.ndarray
        Indices for upsampling azimuth.
    x : np.ndarray
        Indices for upsampling range.
    chunks : dict
        Chunk sizes for the output Dask array.

    Returns
    -------
    xr.DataArray
        The drift-corrected current reference.
    """

    # 1. Initialize Drift Accumulator
    drift_interf = np.full(shape, np.nan, dtype="complex64")

    if save_metrics:
        shape_coh = (shape[0], stable_reference.acquisition_date.size, shape[1], shape[2])
        long_term_coh = np.empty(shape_coh, dtype="float32")
    # 2. Iteratively fill drift_interf with coherent pixels from history
    for iteration, stable_date in enumerate(stable_reference.acquisition_date.values):
        stable_ref_slice = stable_reference.sel(acquisition_date=stable_date)
        coherence = update_drift(
            drift_interf=drift_interf,
            reference=current_reference,
            stable_reference=stable_ref_slice,
            posting=posting,
            coherence_threshold=coherence_threshold,
        )
        if save_metrics:
            long_term_coh[:, iteration, ...] = coherence

    if save_metrics:
        data = {}
        data["long_term_coh"] = (LONG_DIMS, long_term_coh)
        ds = xr.Dataset(data)
        # 3. Write to Disk
        write(
            ds,
            output_path,
            mode="r+",
            skip_read=True,
            consolidated=False,
        )

    # 3. Normalize to Unit Phasor
    magnitude = np.abs(drift_interf)
    safe_magnitude = np.where(magnitude > 0, magnitude, 1.0)
    drift_phasor = drift_interf / safe_magnitude

    mask = np.isnan(drift_phasor) | (drift_phasor == 0)
    drift_phasor[mask] = 1.0

    # 4. Extract shapes and calculate dynamic bounds
    n_bands, n_az, n_rg = drift_phasor.shape
    _, full_az, full_rg = current_reference.shape

    # Calculate posting (block size) dynamically
    block_az = full_az // n_az
    block_rg = full_rg // n_rg

    valid_az = n_az * block_az
    valid_rg = n_rg * block_rg

    # 5. Define shapes for block-wise broadcasting
    shape_slc = (n_bands, n_az, block_az, n_rg, block_rg)
    shape_ph = (n_bands, n_az, 1, n_rg, 1)

    # 6. Apply Correction
    # Slice the valid portion of the reference data
    valid_ref_data = current_reference.data[:, :valid_az, :valid_rg]

    # Rotate the valid reference block by the conjugate of the drift
    correction = valid_ref_data.reshape(shape_slc) * drift_phasor.reshape(shape_ph).conj()
    correction_reshaped = correction.reshape((n_bands, valid_az, valid_rg))

    # 7. Merge back into the full-sized shape
    # We copy the original data first so the un-updated margins are preserved
    corrected_data = current_reference.data.copy()
    # Inject the rotated values strictly into the valid bounds
    corrected_data[:, :valid_az, :valid_rg] = correction_reshaped

    # 8. Reconstruct explicit DataArray
    corrected_reference = xr.DataArray(
        data=corrected_data,
        dims=current_reference.dims,
        coords=current_reference.coords,
        name=current_reference.name,
        attrs=current_reference.attrs,
    )
    return corrected_reference
