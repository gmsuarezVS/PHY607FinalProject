#plotting the 0 contours and their intersections

from numpy import mgrid
from scipy.special import zeta
from matplotlib.pyplot import contour, show
from shapely import MultiLineString
from shapely.plotting import plot_points

sigma, t = mgrid[0:0.95:0.01, 0:50:0.05]
z = zeta(sigma + 1j*t)
u=contour(sigma,t,z.real,[0])
v=contour(sigma,t,z.imag,[0])
plot_points(MultiLineString(u.allsegs[0]) & MultiLineString(v.allsegs[0]),ax=u.axes)

show()

#plotting the magnitude is useful and clearly visually valid in log space

from numpy import mgrid
from scipy.special import zeta
from matplotlib.pyplot import pcolormesh, colorbar, show

sigma,t =mgrid[0:0.95:0.01, 0:50:0.05]
z=zeta(sigma + 1j*t)
pcolormesh(sigma,t,abs(z),norm="log")

show()

#their first instinct (useless visually)

from numpy import mgrid
from scipy.special import zeta
from matplotlib.pyplot import plot, show

sigma,t =mgrid[0:0.95:0.01, 0:50:0.05]
z =zeta(sigma+1j*t)
plot(sigma,z.real)
plot(sigma,z.imag)

show()
