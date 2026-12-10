# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Any

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.testing import stencil_tests
from icon4py.model.atmosphere.dycore.stencils.mo_icon_interpolation_scalar_cells2verts_scalar_ri_dsl import (
    mo_icon_interpolation_scalar_cells2verts_scalar_ri_dsl,
)
from icon4py.model.common import dimension as dims
from icon4py.model.common.grid import base, horizontal as h_grid
from icon4py.model.common.old_states import utils as state_utils
from icon4py.model.common.type_alias import vpfloat, wpfloat
from icon4py.model.testing.stencil_tests import StencilTest


def mo_icon_interpolation_scalar_cells2verts_scalar_ri_dsl_numpy(
    connectivities: dict[gtx.Dimension, np.ndarray], p_cell_in: np.ndarray, c_intp: np.ndarray, horizontal_start: int = 0
) -> np.ndarray:
    v2c = connectivities[dims.V2C]
    c_intp = np.expand_dims(c_intp, axis=-1)
    p_vert_out = np.zeros((v2c.shape[0], p_cell_in.shape[1]), dtype=p_cell_in.dtype)
    p_vert_out[horizontal_start: , :] = np.sum(np.where((v2c != -1)[:, :, np.newaxis], p_cell_in[v2c] * c_intp, 0), axis=1)[horizontal_start:, :]
    return p_vert_out


class TestMoIconInterpolationScalarCells2vertsScalarRiDsl(StencilTest):
    PROGRAM = mo_icon_interpolation_scalar_cells2verts_scalar_ri_dsl
    OUTPUTS = ("p_vert_out",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        p_cell_in: np.ndarray,
        c_intp: np.ndarray,
        horizontal_start: int,
        **kwargs: Any,
    ) -> dict:
        connectivities = stencil_tests.connectivities_asnumpy(grid)
        p_vert_out = mo_icon_interpolation_scalar_cells2verts_scalar_ri_dsl_numpy(
            connectivities, p_cell_in, c_intp, horizontal_start
        )
        return dict(
            p_vert_out=p_vert_out,
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict[str, gtx.Field | state_utils.ScalarType]:
        p_cell_in = data_alloc.random_field(dims.CellDim, dims.KDim, dtype=wpfloat)
        c_intp = data_alloc.random_field(dims.VertexDim, dims.V2CDim, dtype=wpfloat)
        p_vert_out = data_alloc.zero_field(dims.VertexDim, dims.KDim, dtype=vpfloat)
        vertex_domain = h_grid.domain(dims.EdgeDim)
        horizontal_start = grid.start_index(vertex_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_2))

        return dict(
            p_cell_in=p_cell_in,
            c_intp=c_intp,
            p_vert_out=p_vert_out,
            horizontal_start=horizontal_start,
            horizontal_end=gtx.int32(grid.num_vertices),
            vertical_start=0,
            vertical_end=gtx.int32(grid.num_levels),
        )
