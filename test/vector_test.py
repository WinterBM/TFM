import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from traction_force.displacement import dft_displacement
from traction_force.force import tract
from traction_force.plot import plot_dis_vec

import sim
import vector

d = 500  # in pixel
bead_density = 0.02  # in percent
A = 900  # Pascal
E = 1200  # Youngs Modulus in pascal
nu = 0.49
noise = 10
background = 100
sigma = 0.1  # Micrometer
bead_intensity = 200
R = 2  # Micrometer
N = 6  # Number of adhesion spots
C_r = 10  # in micrometer
mue2pix = 0.1  # micrometer per pixel
sigma /= mue2pix

# Generate before
before, pos = sim.generate_before(
    d,
    bead_density,
    noise_level=noise,
    background=background,
    sigma=sigma,
    amplitude=200,
)

plt.figure()
plt.title("Before")
plt.imshow(before, cmap="gray")
# plt.savefig("test/before.tiff")

# Generate after
ux, uy, Fx, Fy = vector.vector_force(d, 0, nu, E, R, d // 2, d // 2)
for i in range(6):
    Cx = C_r / mue2pix * np.cos(i * 2 * np.pi / N) + d // 2
    Cy = C_r / mue2pix * np.sin(i * 2 * np.pi / N) + d // 2
    uxt, uyt, Fxt, Fyt = vector.vector_force(d, A, nu, E, R / mue2pix, Cx, Cy)
    ux += uxt
    uy += uyt
    Fx += Fxt
    Fy += Fyt

# ux = vector.add_gaussian_noise(ux, noise)
# uy = vector.add_gaussian_noise(uy, noise)
after = sim.generate_after_vector(before, pos, ux, uy, background, d, noise, A, sigma)

plt.figure()
plt.title("After")
plt.imshow(after, cmap="gray")
# plt.savefig("test/after.tiff")

# Calculate displacements
result = dft_displacement(before, after, 12, 12)[0] * mue2pix


plot_dis_vec(result, mode="magnitude")
plt.savefig("test/calculated_displacement.jpg")

# Calculate tractions
tractions = tract(result, E, nu, 1, 1e-15, 70, 70, 2)

t = tractions["tractions"].real

plot_dis_vec(t, mode="magnitude")
plt.savefig("test/calculated_traction.jpg")

# print(np.max(result))

Image.fromarray(before).save("test/before.tif")
Image.fromarray(after).save("test/after.tif")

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


plt.show()

# Calculate some metric for reconstructed values
## Compare average traction stress
