import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path
from typing import Any, Self

import numpy as np
import pyvista as pv
from damask import Rotation
from pysdot import OptimalTransport, PowerDiagram

from synthetmic._errors import check_is_fitted
from synthetmic._validate import check_generator_config
from synthetmic.data.utils import DiagramConfig, VoxelGrid
from synthetmic.typing import FloatArray, IntArray, IntSequence
from synthetmic.utils import (
    add_replicants,
    assign_points_to_grains,
    build_domain,
    compute_cell_centers,
)


class Colorby(StrEnum):
    VOLUME = auto()
    PHASE = auto()
    RANDOM = auto()
    ERROR = auto()


@dataclass(frozen=True, slots=True)
class VoronoiEvent:
    """
    Event emitted after each Lloyd iteration during Voronoi diagram generation.

    Attributes
    ----------
    iteration : int
        Current iteration number (1-based).
    total : int
        Total number of Lloyd iterations to be performed.
    centroid_error_norm: float
        Euclidean norm of the difference between the seed positions
        and the corresponding cell centroids.
    """

    iteration: int
    total: int
    centroid_error_norm: float


@dataclass(frozen=True, slots=True)
class LaguerreEvent:
    """
    Event emitted after each Lloyd iteration during Laguerre diagram generation.

    Attributes
    ----------
    iteration : int
        Current iteration number (1-based).
    total : int
        Total number of Lloyd iterations to be performed.
    mean_percentage_error : float
        Mean relative percentage error between the computed and target cell
        volumes.
    max_percentage_error : float
        Maximum relative percentage error between the computed and target cell
        volumes.
    centroid_error_norm : float
        Euclidean norm of the difference between the seed positions
        and the corresponding cell centroids.
    """

    iteration: int
    total: int
    mean_percentage_error: float
    max_percentage_error: float
    centroid_error_norm: float


def _noop_callback(*args, **kwargs) -> None:
    pass


class DiagramGenerator(ABC):
    """
    Base class for diagram generator.

    Parameters
    ----------
    verbose : Deprecated, has no effect. Will be removed in the next release.

    Attributes
    ----------
    pd_ : pysdot.PowerDiagram
        Underlying power diagram object.
    space_dim_in_ : int
        Space dimension seen during fit.
    n_grains_in_ : int
        Number of grains seen during fit.
    """

    pd_: PowerDiagram
    space_dim_in_: int
    n_grains_in_: int

    @abstractmethod
    def fit(
        self,
        config: DiagramConfig,
        *,
        callback: Callable[..., None],
    ) -> Self:
        pass

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        pass

    def voxelise(
        self, points_per_dim: IntSequence, domain: FloatArray | None = None
    ) -> VoxelGrid:
        """
        Voxelise fully periodic and fully non-periodic diagrams.

        Parameters
        ----------
        points_per_dim : IntSequence, shape (N,)
            Number of grid points along each dimension.
        domain : FloatArray or None, optional, default=None
            If not None, it represents the minimum and maximum coordinates of the box
            in each of the d dimensions (d = 2 or 3), and the underlying power diagram will
            be treated as periodic in all dimensions. The positions of the power diagram will be
            mapped to the domain.

        Returns
        -------
        voxel_grid : synthetmic.VoxelGrid
        """
        check_is_fitted(self, ["pd_", "space_dim_in_"])

        origin = self.pd_.get_domain().min_position()
        max_position = self.pd_.get_domain().max_position()
        size = max_position - origin

        if domain is not None:
            for i, bound in enumerate(domain):
                a, b = bound
                if not origin[i] <= a <= b <= max_position[i]:
                    raise ValueError(
                        f"Interval [{a}, {b}] is out of original diagram domain."
                    )

            domain = np.asarray(domain)
            origin = domain[:, 0]
            size = domain[:, 1] - origin

        size = tuple(size)
        origin = tuple(origin)

        if not all(
            len(x) == self.space_dim_in_ for x in (size, origin, points_per_dim)
        ):
            raise ValueError("All space dimensions must match.")

        centers = compute_cell_centers(
            origin=origin, size=size, points_per_dim=points_per_dim
        )
        centers = centers.reshape(-1, self.space_dim_in_)
        grain_indices = assign_points_to_grains(
            points=centers, pd=self.pd_, domain=domain
        )

        return VoxelGrid(
            voxels=grain_indices.reshape(points_per_dim, order="F"),
            origin=origin,
            size=size,
        )

    def get_orientations(self) -> FloatArray:
        """
        Get orientations of each grain in the generated diagram.

        Returns
        -------
        orientations : FloatArray, shape (...,4)

        Notes
        -----
        Currently, this method generates a random orientation for
        each grain in the generated diagram using damask.Rotation.from_random
        function. Therefore, calling it several times will generate different results.

        In future release, a proper implementation will be used for
        generating grain orientations.
        """
        check_is_fitted(self, ["n_grains_in_"])

        return Rotation.from_random(shape=self.n_grains_in_).as_quaternion()

    def get_fitted_volumes(self) -> FloatArray:
        """
        Get the computed diagram cell volumes.

        Returns
        -------
        volumes : FloatArray
        """
        check_is_fitted(self, ["pd_"])
        return self.pd_.integrals()

    def get_mesh(self) -> pv.UnstructuredGrid | pv.PolyData:
        """
        Get the underlying diagram mesh as a pyvista PolyData or UnstructuredGrid data object.

        Returns
        ------
        mesh : pyvista.UnstructuredGrid or pyvista.PolyData
        """
        check_is_fitted(self, ["pd_"])

        with tempfile.TemporaryDirectory() as tmpdir:
            filename = Path(tmpdir) / "diagram.vtk"
            self.pd_.display_vtk(str(filename), points=None, centroids=None)

            return pv.read(filename)

    def get_positions(self) -> FloatArray:
        """
        Get the final positions of seeds.

        Returns
        -------
        positions : FloatArray
        """
        check_is_fitted(self, ["pd_"])
        return self.pd_.get_positions()

    def get_centroids(self) -> FloatArray:
        """
        Get the centroids of the cells in the Voronoi diagram.

        Returns
        -------
        centroids : FloatArray
        """
        check_is_fitted(self, ["pd_"])
        return self.pd_.centroids()

    def get_vertices(self) -> dict[int, list]:
        """
        Get the vertices of cells in the diagram.

        Returns
        -------
        vertices : dict[str, list]
            A dictionary with keys as cell ids and values as the
            corresponding vertices.

        Notes
        -----
        In 2D, the output format looks like this:

        {
            0: [v_1, v_2, ...],
            ...
            n-1: [v_1, v_2, ...],

        }
        where n is the number of cells or grains.

        In 3D, the format looks like this:

        {
            0: [[v_1, v_2, ...], [v_1, v_2, ...], ...],
            ...
            n-1: [[v_1, v_2, ...], [v_1, v_2, ...], ...],

        }
        where n is the number of cells or grains. Note that the inner
        list of vertices for each cell corresponds to the face vertices.
        """
        check_is_fitted(self, ["pd_", "space_dim_in_"])
        res = {}

        if self.space_dim_in_ == 2:
            offsets, coords = self.pd_.cell_polyhedra()

            for i in range(len(offsets) - 1):
                s, e = offsets[i : i + 2]
                res[i] = coords[s:e].tolist()

        elif self.space_dim_in_ == 3:
            offsets_polyhedra, offsets_polygon, coords = self.pd_.cell_polyhedra()

            for i in range(len(offsets_polyhedra) - 1):
                s1, e1 = offsets_polyhedra[i : i + 2]
                sub_offsets = offsets_polygon[
                    s1 : e1 + 1
                ]  # 1 is added to e1 to get the correct vertex index

                cell_vertices = []

                for j in range(len(sub_offsets) - 1):
                    s2, e2 = sub_offsets[j : j + 2]

                    cell_vertices.append(coords[s2:e2].tolist())

                res[i] = cell_vertices

        return res

    def get_weights(self) -> FloatArray:
        """
        Get the weights of the diagram.

        Returns
        -------
        weights : FloatArray
        """
        check_is_fitted(self, ["pd_"])
        return self.pd_.get_weights()

    def to_vtk(self, filename: str | Path) -> None:
        """
        Write the generated diagram to .vtk file; filename must ends with .vtk.
        """
        check_is_fitted(self, ["pd_"])

        if Path(filename).suffix != ".vtk":
            raise ValueError("filename suffix must be .vtk")

        self.pd_.display_vtk(filename=filename, points=False, centroids=False)

    def plot(
        self,
        colorby: str = "volume",
        target_volumes: FloatArray | None = None,
        phases: IntArray | None = None,
        colormap: str = "tab20",
        opacity: float = 1.0,
        plotter: pv.Plotter | None = None,
        show_edges: bool = True,
        show_scalar_bar: bool = True,
        show_positions: bool = False,
    ) -> pv.Plotter:
        """
        Plot the generated diagram as pyvista figure.

        Parameters
        ----------
        colorby : str, optional, options: {"volume", "error", "phase", "random"}
            specifies how to color the diagram.
        target_volumes : FloatArray or None, optional
            target volumes to use if `colorby="error"`
        phases : IntArray or None, optional
            phases to use if `colorby="phase"`
        colormap : str, optional
            a string representing one of the supported colormaps in the matplotlib library.
        opacity : float, optional
            pyvista figure opacity.
        plotter : pyvista.Plotter or None, optional
            pyvista's Plotter object to start with, if None, a new object will be created.
        show_edges : bool, optional
            whether to show cell edges or not.
        show_scalar_bar : bool, optional
            whether to show scalar bar or not.
        show_positions : bool, optional
            whether to show final seed positions or not.

        Returns
        -------
        pyvista.Plotter
        """
        check_is_fitted(self, ["pd_"])

        if colorby not in Colorby:
            raise ValueError(
                f"Invalid colorby: {colorby}. Value must be one of {', '.join(Colorby)}"
            )

        fitted_volumes = self.get_fitted_volumes()

        match colorby:
            case Colorby.ERROR:
                if target_volumes is None:
                    raise ValueError(
                        f"target_volumes must be provided if colorby is {colorby}."
                    )

                target_volumes = np.asarray(target_volumes)
                scalars = np.abs(fitted_volumes - target_volumes) * 100 / target_volumes

            case Colorby.PHASE:
                if phases is None:
                    raise ValueError(
                        f"phases must be provided if colorby is {colorby}."
                    )
                scalars = np.asarray(phases, dtype=float)

            case Colorby.VOLUME:
                scalars = fitted_volumes

            case Colorby.RANDOM:
                scalars = np.random.rand(fitted_volumes.shape[0])

        mesh = self.get_mesh()
        mesh.cell_data[colorby] = scalars[mesh.cell_data["num"].astype(int)]
        clim = scalars.min(), scalars.max()

        if plotter is None:
            plotter = pv.Plotter()

        plotter.add_mesh(
            mesh,
            scalars=colorby,
            clim=clim,
            show_edges=show_edges,
            show_scalar_bar=show_scalar_bar,
            lighting=False,
            cmap=colormap,
            opacity=opacity,
        )

        if show_positions:
            positions = self.get_positions()
            n_samples, space_dim = positions.shape
            if space_dim == 2:
                positions = np.column_stack((positions, np.zeros(n_samples)))
            plotter.add_points(
                points=positions,
                render_points_as_spheres=True,
                color="black",
                point_size=5,
            )

        if self.space_dim_in_ == 2:
            plotter.camera_position = "xy"

        return plotter


class VoronoiDiagramGenerator(DiagramGenerator):
    """
    Voronoi diagram generator.

    Parameters
    ----------
    n_iter : int, optional
        Number of iterations of Lloyd's algorithm (move each seed to the
        centroid of its cell). If it is set to 0, then no Lloyd's iteration
        will be performed.
    damp_param : float [0, 1], optional
        The damping parametr of the damped Lloyd step; value must be between
        0 and 1 (inclusive at both ends).

    Attributes
    ----------
    centroid_error_norm_ : float
        Euclidean norm of the difference between the seed positions
        and the corresponding cell centroids.
    """

    def __init__(self, n_iter: int = 5, damp_param: float = 1.0) -> None:
        check_generator_config(
            tol=None,
            n_iter=n_iter,
            damp_param=damp_param,
        )

        self.n_iter = n_iter
        self.damp_param = damp_param

    def fit(
        self,
        config: DiagramConfig,
        *,
        callback: Callable[[VoronoiEvent], None] = _noop_callback,
    ) -> Self:
        """
        Fit Voronoi diagram on a given diagram configuration.

        Parameters
        ----------
        config : SynthetMic.DiagramConfig
            Diagram configuration.
        callback : callable, optional
            Invoked after every Lloyd iteration.

        Returns
        -------
        generator : synthetmic.VoronoiDiagramGenerator
            Fitted synthetmic.VoronoiDiagramGenerator.
        """
        if not np.allclose(config.initial_weights, config.initial_weights[0]):
            raise ValueError("Weights must either be all zero or equal.")

        omega, boxsize = build_domain(domain=config.domain, periodic=config.periodic)

        n_grains, space_dim = config.seeds.shape
        self.n_grains_in_ = n_grains
        self.space_dim_in_ = space_dim

        pd = PowerDiagram(
            positions=config.seeds, weights=config.initial_weights, domain=omega
        )
        if config.periodic is not None:
            add_replicants(obj=pd, periodic=config.periodic, boxsize=boxsize)

        positions = pd.get_positions()
        centroids = pd.centroids()
        centroid_error_norm = np.linalg.norm(centroids - positions)

        if self.n_iter > 0:
            for k in range(self.n_iter):
                positions = (
                    1 - self.damp_param
                ) * positions + self.damp_param * centroids

                pd.set_positions(positions)
                centroids = pd.centroids()
                centroid_error_norm = np.linalg.norm(centroids - positions)

                callback(
                    VoronoiEvent(
                        iteration=k + 1,
                        total=self.n_iter,
                        centroid_error_norm=centroid_error_norm,
                    )
                )

        self.pd_ = pd
        self.data_pos_norm_ = centroid_error_norm

        return self

    def get_params(self) -> dict[str, Any]:
        """
        Get the parameters of this instance as a dictionary.

        Returns
        -------
        params : dist[str, Any]
        """

        return dict(n_iter=self.n_iter, damp_param=self.damp_param)


class LaguerreDiagramGenerator(DiagramGenerator):
    """
    Fit Laguerre diagram on a given diagram configuration.

    Parameters
    ----------
    tol : float, optional
        Relative percentage error for volumes.
    n_iter : int, optional
        Number of iterations of Lloyd's algorithm (move each seed to the
        centroid of its cell). If it is set to 0, then no Lloyd's iteration
        will be performed.
    damp_param : float [0, 1], optional
        The damping parametr of the damped Lloyd step; value must be between
        0 and 1 (inclusive at both ends).

    Attributes
    ----------
    mean_percentage_error_ : float
        Mean relative percentage error between the computed and target cell
        volumes.
    max_percentage_error_ : float
        Maximum relative percentage error between the computed and target cell
        volumes.
    centroid_error_norm_ : float
        Euclidean norm of the difference between the seed positions
        and the corresponding cell centroids.
    """

    def __init__(self, tol: float = 1.0, n_iter: int = 5, damp_param: float = 1.0):
        check_generator_config(
            tol=tol,
            n_iter=n_iter,
            damp_param=damp_param,
        )

        self.tol = tol
        self.n_iter = n_iter
        self.damp_param = damp_param

    def _compute_errors(self, y_hat: FloatArray, y: FloatArray) -> tuple[float, float]:
        percentage_errors = 100.0 * np.abs(y_hat - y) / y
        return percentage_errors.mean(), percentage_errors.max()

    def fit(
        self,
        config: DiagramConfig,
        *,
        callback: Callable[[LaguerreEvent], None] = _noop_callback,
    ) -> Self:
        """
        Fit Laguerre diagram on a given diagram configuration.

        Parameters
        ----------
        config : SynthetMic.DiagramConfig
            Diagram configuration.
        callback: callable, optional
            Invoked after every Lloyd iteration.

        Returns
        -------
        generator : synthetmic.LaguerreDiagramGenerator
            Fitted synthetmic.LaguerreDiagramGenerator.

        References
        ----------
        This function implements Algorithm 1 and 2 from the following paper:

        Bourne, D.P., Kok, P.J.J., Roper, S.M. & Spanjer, W.D.T. (2020)
        Laguerre tessellations and polycrystalline microstructures:
        A fast algorithm for generating grains of given volumes,
        Philosophical Magazine, 100, 2677-2707.
        https://www.tandfonline.com/doi/full/10.1080/14786435.2020.1790053
        """

        n_grains, space_dim = config.seeds.shape
        self.n_grains_in_ = n_grains
        self.space_dim_in_ = space_dim

        # Turn the relative percentage error into an absolute error tolerance
        # by using the smallest volume
        err_tol = np.min(config.volumes) * self.tol / 100.0

        # Set up the optimal transport problem
        omega, boxsize = build_domain(domain=config.domain, periodic=config.periodic)
        ot = OptimalTransport(
            positions=config.seeds,
            masses=config.volumes,
            weights=config.initial_weights,
            domain=omega,
            obj_max_dm=err_tol,
            verbosity=0,
        )

        add_replicants(obj=ot, periodic=config.periodic, boxsize=boxsize)

        mean_percentage_error = max_percentage_error = centroid_error_norm = np.nan
        if self.n_iter == 0:
            ot.adjust_weights()
            mean_percentage_error, max_percentage_error = self._compute_errors(
                y_hat=ot.pd.integrals(), y=config.volumes
            )
            centroid_error_norm = np.linalg.norm(
                ot.get_centroids() - ot.get_positions()
            )

        else:
            _EMPTY_CELL_VOLUME_TOL = 1e-10
            positions = config.seeds.copy()
            for k in range(self.n_iter):
                positions = (
                    1 - self.damp_param
                ) * positions + self.damp_param * ot.get_centroids()
                ot.set_positions(positions)

                # Solve the optimal transport problem.
                # If moving the seeds and maintaining the weights gives a cell that is
                # empty, then we have a bad initial guess for the OT solver.
                # Check whether the smallest volume is bigger than some tolerance:
                # if so, then use the same weights; if not, reset the weights to initial_weights.
                if np.min(ot.pd.integrals()) > _EMPTY_CELL_VOLUME_TOL:
                    ot.adjust_weights()
                else:
                    ot.set_weights(config.initial_weights)
                    ot.adjust_weights()

                mean_percentage_error, max_percentage_error = self._compute_errors(
                    y_hat=ot.pd.integrals(), y=config.volumes
                )
                centroid_error_norm = np.linalg.norm(
                    ot.get_centroids() - ot.get_positions()
                )

                callback(
                    LaguerreEvent(
                        iteration=k + 1,
                        total=self.n_iter,
                        max_percentage_error=max_percentage_error,
                        mean_percentage_error=mean_percentage_error,
                        centroid_error_norm=centroid_error_norm,
                    )
                )

        self.pd_ = ot.pd
        self.mean_percentage_error_ = mean_percentage_error
        self.max_percentage_error_ = max_percentage_error
        self.centroid_error_norm_ = centroid_error_norm

        return self

    def get_params(self) -> dict[str, Any]:
        """
        Get the parameters of this instance as a dictionary.

        Returns
        -------
        params : dist[str, Any]
        """

        return dict(tol=self.tol, n_iter=self.n_iter, damp_param=self.damp_param)
