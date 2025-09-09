# Gray–Scott Reaction–Diffusion Simulator

An interactive 2D Gray–Scott reaction–diffusion simulator with real-time parameter sliders (feed F and kill k), painting, and image export. Implemented with NumPy and Pygame.

## Features
- **Interactive sliders**: adjust feed (F) and kill (k) in real time
- **Mouse painting**: add chemical V locally to trigger new patterns
- **Realtime control**: pause/resume, step rate, brush size, reset
- **Export**: save the current pattern as `final_pattern.png`

---

## Mathematical Model
This project simulates the Gray–Scott model for two reacting and diffusing species U and V on a periodic 2D domain.

The PDE system is:

\[
\begin{aligned}
\frac{\partial u}{\partial t} &= D_u \nabla^2 u\; -\; u v^2\; +\; F (1 - u),\\
\frac{\partial v}{\partial t} &= D_v \nabla^2 v\; +\; u v^2\; -\; (F + k) v,
\end{aligned}
\]

where:
- **u, v**: concentrations of species U and V (in [0, 1])
- **D_u, D_v**: diffusion coefficients
- **F**: feed rate of U
- **k**: kill rate of V

Typical Gray–Scott behavior (spots, stripes, labyrinthine patterns) emerges for specific (F, k) ranges.

---

## Discretization and Algorithm
- **Grid**: square N×N lattice (default N = 256), values stored as 32-bit floats
- **Spatial operator**: 5-point Laplacian with periodic boundaries implemented by array rolls
  - `laplacian(a) = -4a + roll(a,+x) + roll(a,-x) + roll(a,+y) + roll(a,-y)`
- **Time stepping**: explicit forward Euler with timestep `dt = 1.0`
- **Update**:
  - `uvv = u * v^2`
  - `du = D_u * laplacian(u) - uvv + F * (1 - u)`
  - `dv = D_v * laplacian(v) + uvv - (F + k) * v`
  - `u <- clip(u + dt * du, 0, 1)`; `v <- clip(v + dt * dv, 0, 1)`
- **Seeding**: central square seeded with V=1, U=0 plus small uniform noise for symmetry breaking

Default parameters in code:
- `D_u = 0.16`, `D_v = 0.08`
- `F = 0.037`, `k = 0.06`
- `dt = 1.0`

---

## Installation
Requires Python 3.9+.

```bash
pip install -r requirements.txt
```

Dependencies:
- `numpy>=1.24`
- `pygame>=2.5`

On Windows, if you see a popup about permissions or missing DLLs, ensure VC++ redistributables are installed and your Python is 64-bit.

---

## Usage
Run the simulator:

```bash
python Reaction-diffusion.py
```

### Controls
- **Sliders** (bottom panel):
  - Feed `F` in [0.0, 0.1]
  - Kill `k` in [0.0, 0.1]
- **Keyboard**:
  - `Space`: pause/resume
  - `R`: reset to initial seed
  - `S`: save current pattern to `final_pattern.png`
  - `Left/Right`: decrease/increase steps per frame (1–10)
  - `Up/Down`: increase/decrease brush radius (1–40)
  - `Esc`: quit
- **Mouse**:
  - Left-click/drag over the simulation area to paint chemical V

### Display
- Simulation grid size: 256×256
- Display scale: 2× (effective window for grid 512×512)
- Bottom HUD shows FPS, step rate, brush size, and key hints

---

## Parameter Tips
Classic Gray–Scott regimes often used in literature/graphics:
- **Mazes/stripes**: around F≈0.02–0.04, k≈0.05–0.07
- **Spots/Turing patterns**: around F≈0.03–0.05, k≈0.055–0.07
- **Oscillatory/transient**: larger F or smaller k

Small changes in F and k can dramatically alter patterns. Painting V locally can nucleate spots or waves.

---

## Implementation Notes
- Periodic boundary conditions via `numpy.roll`
- Computation in single precision (`float32`) for speed
- Rendering maps V concentration to grayscale
- All updates vectorized; no Python loops in the core step

---

## References
- Gray, P., & Scott, S. K. (1984, 1985). Chemical oscillations and instabilities. Reaction-diffusion model papers.
- Pearson, J. E. (1993). Complex patterns in a simple system. Science, 261(5118), 189–192.
- Witkin, A., & Kass, M. (1991). Reaction-diffusion textures. SIGGRAPH.
- Tyson, J. J., & Keener, J. P. (1988). Singular perturbation theory of traveling waves in reaction-diffusion.
- Good parameter compendium and interactive demos can be found online; search “Gray–Scott parameter space”.

---

## License
Specify a license (e.g., MIT) if publishing; otherwise GitHub will default to “All rights reserved”.
