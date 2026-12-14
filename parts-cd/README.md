# PHY 607 · Riemann zeta zeros

Parts C and D search the rectangle 0 ≤ Re(s) ≤ 1, 10 ≤ Im(s) ≤ 50.

- C counts zeros by summing phase increments using 256 samples per edge of each rectangle. Horizontal cuts separate roots with distinct imaginary parts. In a single-root box, the first moment of ζ′/ζ gives the location, using 512 samples per edge.
- D samples overlapping circles, uses an FFT to build local Taylor polynomials, and finds their roots from companion-matrix eigenvalues.
  Circles of radius 2 move up the strip in steps of 2. Each center at height t
  keeps roots in [t − 1, t + 1) within the target rectangle.
  With 256 samples per circle, compare the count and maximum |ζ(s)| at
  degrees 8, 12 and 16. The plot uses degree 16.

## Run

From the repository root, enter `parts-cd`. The eight slides in `Slides-CD.pdf` cover these two methods. Set up Python once in this folder.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

With the environment active, run `python run.py`. It prints roots, residuals,
Part D convergence and timings, and saves `zeros.png`.

`run.py` contains both methods. `part_c()` and `part_d()` return lists of complex roots.
Run the tests with `python -m unittest -v`.
