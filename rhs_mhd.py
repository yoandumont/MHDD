import numpy as np

from state import (
    IRHO, IVX, IVY, IVZ, IP, IBX, IBY, IBZ,
    IU_RHO, IU_MX, IU_MY, IU_MZ, IU_BX, IU_BY, IU_BZ, IU_E,
    conservative_to_primitive,
)
from operators import divergence, curl, cross


def compute_mhd_rhs(U, grid, gamma=5.0 / 3.0, eta=1.0e-4):
    """
    Calcule le membre de droite des équations de MHD résistive :

        dU/dt = RHS(U)

    Convention des variables conservatives :
        U[..., 0] = rho
        U[..., 1] = rho * vx
        U[..., 2] = rho * vy
        U[..., 3] = rho * vz
        U[..., 4] = Bx
        U[..., 5] = By
        U[..., 6] = Bz
        U[..., 7] = E
    """
    rhs = np.zeros_like(U)

    # Reconstruction des variables primitives
    W = conservative_to_primitive(U, gamma=gamma)

    rho = W[..., IRHO]
    vx  = W[..., IVX]
    vy  = W[..., IVY]
    vz  = W[..., IVZ]
    p   = W[..., IP]
    bx  = W[..., IBX]
    by  = W[..., IBY]
    bz  = W[..., IBZ]

    E = U[..., IU_E]

    b2 = bx**2 + by**2 + bz**2
    ptot = p + 0.5 * b2
    vdotb = vx * bx + vy * by + vz * bz

    # ========================================================
    # 1) Masse
    # d(rho)/dt = - div(rho v)
    # ========================================================
    mass_flux_x = rho * vx
    mass_flux_y = rho * vy
    mass_flux_z = rho * vz

    rhs[..., IU_RHO] = -divergence(
        mass_flux_x, mass_flux_y, mass_flux_z, grid
    )

    # ========================================================
    # 2) Quantité de mouvement
    #
    # T_ij = rho v_i v_j + (p + B^2/2) delta_ij - B_i B_j
    # d(m_i)/dt = - d_j T_ij
    # ========================================================

    # Equation pour mx
    fx_mx = rho * vx * vx + ptot - bx * bx
    fy_mx = rho * vy * vx       - by * bx
    fz_mx = rho * vz * vx       - bz * bx

    rhs[..., IU_MX] = -divergence(fx_mx, fy_mx, fz_mx, grid)

    # Equation pour my
    fx_my = rho * vx * vy       - bx * by
    fy_my = rho * vy * vy + ptot - by * by
    fz_my = rho * vz * vy       - bz * by

    rhs[..., IU_MY] = -divergence(fx_my, fy_my, fz_my, grid)

    # Equation pour mz
    fx_mz = rho * vx * vz       - bx * bz
    fy_mz = rho * vy * vz       - by * bz
    fz_mz = rho * vz * vz + ptot - bz * bz

    rhs[..., IU_MZ] = -divergence(fx_mz, fy_mz, fz_mz, grid)

    # ========================================================
    # 3) Induction
    #
    # dB/dt = curl(v x B - eta J)
    # avec J = curl(B)
    # ========================================================
    jx, jy, jz = curl(bx, by, bz, grid)

    vxb_x, vxb_y, vxb_z = cross(vx, vy, vz, bx, by, bz)

    ex = vxb_x - eta * jx
    ey = vxb_y - eta * jy
    ez = vxb_z - eta * jz

    dbx_dt, dby_dt, dbz_dt = curl(ex, ey, ez, grid)

    rhs[..., IU_BX] = dbx_dt
    rhs[..., IU_BY] = dby_dt
    rhs[..., IU_BZ] = dbz_dt

    # ========================================================
    # 4) Energie
    #
    # F_E = (E + p_tot) v - (v.B) B + eta (J x B)
    # dE/dt = - div(F_E)
    # ========================================================
    jxb_x, jxb_y, jxb_z = cross(jx, jy, jz, bx, by, bz)

    fe_x = (E + ptot) * vx - vdotb * bx + eta * jxb_x
    fe_y = (E + ptot) * vy - vdotb * by + eta * jxb_y
    fe_z = (E + ptot) * vz - vdotb * bz + eta * jxb_z

    rhs[..., IU_E] = -divergence(fe_x, fe_y, fe_z, grid)

    return rhs