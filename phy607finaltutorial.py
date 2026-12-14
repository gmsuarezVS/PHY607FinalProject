from numpy import mgrid
from scipy.special import zeta
from matplotlib.pyplot import contour, show
from shapely import MultiLineString
from shapely.plotting import plot_points

sigma, t = mgrid[0:0.95:0.01, 0:50:0.05]
z = zeta(sigma + 1j*t)

u=contour(sigma, t, z.real, [0])
v=contour(sigma, t, z.imag, [0])

show()