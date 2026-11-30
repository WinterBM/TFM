import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from traction_force.displacement import dft_displacement
from traction_force.force import tract
from traction_force.plot import plot_dis_vec

import sim
import vector

d = 360
bead_density = 9
A = 900
E = 1200
nu = 0.49
noise = 10
background = 100
sigma = 1
bead_intensity = 200
R = 10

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
ux, uy, Fx, Fy = vector.vector_force(d, A, nu, E, R)
# ux = vector.add_gaussian_noise(ux, noise)
# uy = vector.add_gaussian_noise(uy, noise)
after = sim.generate_after_vector(before, pos, ux, uy, background, d, noise, A, sigma)

plt.figure()
plt.title("After")
plt.imshow(after, cmap="gray")
# plt.savefig("test/after.tiff")

# Calculate displacements
result = dft_displacement(before, after, 12, 12)[0]


plot_dis_vec(result, mode="magnitude")
plt.savefig("test/calculated_displacement.pdf")

# Calculate tractions
tractions = tract(result, E, nu, 1, 1e-15, 70, 70, 2)

t = tractions["tractions"].real

plot_dis_vec(t, mode="magnitude")
plt.savefig("test/calculated_traction.pdf")

# print(np.max(result))

Image.fromarray(before).save("test/before.tif")
Image.fromarray(after).save("test/after.tif")

plt.figure()
plt.imshow(np.sqrt(ux**2 + uy**2))
plt.title("True Displacements")
plt.savefig("test/True_Displacement.pdf")

plt.figure()
plt.imshow(np.sqrt(Fx**2 + Fy**2))
plt.title("True Tractions")
plt.savefig("test/True_Tractions.pdf")


plt.show()

# Calculate differences in displacements
print(np.sum(result[:, :, 1] ** 2 - ux[::13, ::13] ** 2) / (50 * 50))
