import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.registration import optical_flow_ilk
from traction_force.displacement import dft_displacement, elastix_displacement
from traction_force.force import tract
from traction_force.plot import plot_dis_vec

import sim
import vector

d = 700  # in pixel
bead_density = 0.02  # in percent
A = 200  # Pascal
E = 1200  # Youngs Modulus in pascal
nu = 0.49
noise = 10
background = 100
sigma = 0.1  # Micrometer
R = 1  # Micrometer; Radius of Adhesion spot
N = 6  # Number of adhesion spots
C_r = 10  # in micrometer; Radius of Cell
mue2pix = 0.0772  # micrometer per pixel
intensity = 200  # Intenstiy of beads
grid = 6


def Pipeline(
    d,
    bead_density,
    A,
    E,
    nu,
    noise,
    background,
    sigma,
    R,
    N,
    C_r,
    mue2pix,
    intensity,
    grid,
):
    sigma /= mue2pix

    # Generate before
    before, pos = sim.generate_before(
        d,
        bead_density,
        noise_level=noise,
        background=background,
        sigma=sigma,
        amplitude=intensity,
    )

    # Generate after
    ux, uy, Fx, Fy = vector.vector_force(d, 0, nu, E, R, d // 2, d // 2, mue2pix)
    for i in range(N):
        Cx = C_r / mue2pix * np.cos(i * 2 * np.pi / N) + d // 2
        Cy = C_r / mue2pix * np.sin(i * 2 * np.pi / N) + d // 2
        uxt, uyt, Fxt, Fyt = vector.vector_force(
            d, A, nu, E, R / mue2pix, Cx, Cy, mue2pix
        )
        ux += uxt
        uy += uyt
        Fx += Fxt
        Fy += Fyt

    # ux = vector.add_gaussian_noise(ux, noise)
    # uy = vector.add_gaussian_noise(uy, noise)
    after = sim.generate_after_vector(
        before, pos, ux / mue2pix, uy / mue2pix, background, d, noise, intensity, sigma
    )

    # plt.savefig("test/after.tiff")

    # Calculate displacements
    result = dft_displacement(before, after, grid, grid)[0] * mue2pix
    # dis = optical_flow_ilk(after, before, radius=12) * mue2pix
    # result = np.stack([dis[1], dis[0]], axis=-1)
    # result = elastix_displacement(after, before, grid, grid, grid, grid) * mue2pix

    # Calculate tractions
    tractions = tract(result, E, nu, mue2pix, 1e-15, 70, 70, 2, [True, grid])

    t = tractions["tractions"].real

    return result, t, ux, uy, Fx, Fy, after, before


result, t, ux, uy, Fx, Fy, after, before = Pipeline(
    d,
    bead_density,
    A,
    E,
    nu,
    noise,
    background,
    sigma,
    R,
    N,
    C_r,
    mue2pix,
    intensity,
    grid,
)


plot_dis_vec(t, mode="field")
plt.savefig("test/calculated_traction.jpg")

# print(np.max(result))

# Image.fromarray(before).save("test/before.tif")
# Image.fromarray(after).save("test/after.tif")

plt.figure()
plt.imshow(np.sqrt(ux**2 + uy**2))
plt.title("True Displacements")
plt.colorbar()
plt.savefig("test/True_Displacement.jpg")

plt.figure()
plt.imshow(np.sqrt(Fx**2 + Fy**2))
plt.title("True Tractions")
plt.colorbar()
plt.savefig("test/True_Tractions.jpg")

plot_dis_vec(result, mode="field")
plt.savefig("test/calculated_displacement.jpg")

plt.figure()
plt.title("After")
plt.imshow(after, cmap="gray")

plt.figure()
plt.title("Before")
plt.imshow(before, cmap="gray")
# plt.savefig("test/before.tiff")


# Debug
print("Maxium displacement is:", np.max(np.sqrt(ux**2 + uy**2)))

# Calculate some metric for reconstructed values
## Compare mean stress
F = np.sqrt(Fx**2 + Fy**2)
print("Mean stress of ground truth in the entire field of view is:", np.mean(F))

t = np.sqrt(t[:, :, 0] ** 2 + t[:, :, 1] ** 2)
print("Mean stress of reconstructed stress in the entire field of view is:", np.mean(t))

## Total Force
force_truth = np.sum(F) * mue2pix**2
print("Total force of ground truth in the entire field of view is:", force_truth)

force_rec = np.sum(t) * grid**2 * mue2pix**2
print("Total force of reconstructed stress in the entire field of view is:", force_rec)


def metrics(F, t, R, mue2pix, grid):
    ## Downsample and compare pixel wise:
    F_down = F[::grid, ::grid]
    F_down = F_down[: t.shape[0], : t.shape[1]]
    print(
        "Difference per pixel in the mean is:",
        np.mean(np.abs(F_down - t)),
    )

    ## Metric by Schwarz
    tDTMA = 0
    SNR = 0
    t_masked = np.copy(t)
    DTMB_inverse = 0
    R_rec = R * 2 / (mue2pix * grid)
    for i in range(N):
        Cx = C_r / (mue2pix * grid) * np.cos(i * 2 * np.pi / N) + t.shape[1] // 2
        Cy = C_r / (mue2pix * grid) * np.sin(i * 2 * np.pi / N) + t.shape[0] // 2
        tDTMA += np.mean(
            t[int(Cy - R_rec) : int(Cy + R_rec), int(Cx - R_rec) : int(Cx + R_rec)]
            - F_down[
                int(Cy - R_rec) : int(Cy + R_rec),
                int(Cx - R_rec) : int(Cx + R_rec),
            ]
        ) / np.mean(
            F_down[
                int(Cy - R_rec) : int(Cy + R_rec),
                int(Cx - R_rec) : int(Cx + R_rec),
            ]
        )
        SNR += np.mean(
            t[int(Cy - R_rec) : int(Cy + R_rec), int(Cx - R_rec) : int(Cx + R_rec)]
        )
        t_masked[
            int(Cy - R_rec) : int(Cy + R_rec), int(Cx - R_rec) : int(Cx + R_rec)
        ] = np.nan
        DTMB_inverse += F_down[
            int(Cy - R_rec) : int(Cy + R_rec),
            int(Cx - R_rec) : int(Cx + R_rec),
        ]

    tDTMA /= N
    SNR /= N * np.std(t_masked, where=np.invert(np.isnan(t_masked)))
    DTMB = N * np.mean(t_masked, where=np.invert(np.isnan(t_masked))) / DTMB_inverse

    prim_SNR = np.mean(t) / np.std(t)
    prim_tDTMA = np.mean(t - F_down) / (np.mean(F_down) * N)
    mean_diff_t = np.mean(np.abs(F_down - t)) / np.max(t)

    ## Displacments
    u_down = np.sqrt(ux**2 + uy**2)[::grid, ::grid]
    u_down = u_down[: t.shape[0], : t.shape[1]]
    u_rec = np.sqrt(result[:, :, 0] ** 2 + result[:, :, 1] ** 2)

    mean_dif_u = np.mean(np.abs(u_down - u_rec)) / np.max(u_down)

    return mean_dif_u, mean_diff_t, tDTMA, prim_tDTMA, SNR, prim_SNR, DTMB


mean_dif_u, mean_diff_t, tDTMA, prim_tDTMA, SNR, prim_SNR, DTMB = metrics(
    F, t, R, mue2pix, grid
)

print("Mean difference in displacments per pixel normalized is:", mean_dif_u)
print("Mean difference in stress per pixel normalized is:", mean_diff_t)
print("tDTMA:", tDTMA)
print("Pirmitive tDTMA:", prim_tDTMA)
print("SNR:", SNR)
print("Primitve SNR:", prim_SNR)
print("DTMB:", DTMB)

# Noise increase


def mean(l):
    return sum(l) / len(l)


mdu = []
mdt = []
tDTMAS = []
prim_tDTMAS = []
SNRS = []
prim_SNRS = []
DTMBS = []
noises = []
for noi in range(1, 200, 10):
    tempmdu = []
    tempmdt = []
    temptDTMAS = []
    tempprim_tDTMAS = []
    tempSNRS = []
    tempprim_SNRS = []
    tempDTMBS = []
    print(noi)

    for i in range(1):
        result, t, ux, uy, Fx, Fy, after, before = Pipeline(
            d,
            bead_density,
            A,
            E,
            nu,
            noi,
            background,
            sigma,
            R,
            N,
            C_r,
            mue2pix,
            intensity,
            grid,
        )
        F = np.sqrt(Fx**2 + Fy**2)
        t_mag = np.sqrt(t[:, :, 0] ** 2 + t[:, :, 1] ** 2)
        (
            mean_dif_utemp,
            mean_diff_ttemp,
            tDTMAtemp,
            prim_tDTMAtemp,
            SNRtemp,
            prim_SNRtemp,
            DTMB_temp,
        ) = metrics(F, t_mag, R, mue2pix, grid)
        tempmdu.append(mean_dif_utemp)
        tempmdt.append(mean_diff_ttemp)
        temptDTMAS.append(tDTMAtemp)
        tempprim_tDTMAS.append(prim_tDTMAtemp)
        tempSNRS.append(SNRtemp)
        tempprim_SNRS.append(prim_SNRtemp)
        tempDTMBS.append(DTMB_temp)

    mdu.append(mean(tempmdu))
    mdt.append(mean(tempmdt))
    tDTMAS.append(mean(temptDTMAS))
    prim_tDTMAS.append(mean(tempprim_tDTMAS))
    SNRS.append(mean(tempSNRS))
    prim_SNRS.append(mean(tempprim_SNRS))
    DTMBS.append(mean(tempDTMBS))
    noises.append(noi)

plt.figure()
plt.title("Mean difference in u")
plt.scatter(noises, mdu)
plt.plot(noises, mdu)
plt.savefig("test/MeanDiffinU.jpg")

plt.figure()
plt.title("Mean difference in t")
plt.scatter(noises, mdt)
plt.plot(noises, mdt)
plt.savefig("test/MeanDiffinT.jpg")

plt.figure()
plt.title("tDTMA")
plt.scatter(noises, tDTMAS)
plt.plot(noises, tDTMAS)
plt.savefig("test/tDTMA.jpg")

plt.figure()
plt.title("Primitive tDTMA")
plt.scatter(noises, prim_tDTMAS)
plt.plot(noises, prim_tDTMAS)
plt.savefig("test/primtDTMA.jpg")

plt.figure()
plt.title("SNR")
plt.scatter(noises, SNRS)
plt.plot(noises, SNRS)
plt.savefig("test/SNR.jpg")

plt.figure()
plt.title("Primitive SNR")
plt.scatter(noises, prim_SNRS)
plt.plot(noises, prim_SNRS)
plt.savefig("test/PrimSNR.jpg")

plt.show()
