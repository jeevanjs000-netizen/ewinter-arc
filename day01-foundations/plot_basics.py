import numpy as np
import matplotlib.pyplot as plt

t=np.linspace(0,1,1000)
y=np.sin(2*np.pi*5*t) #np.sin generates sine of an array of 2piFt

plt.plot(t,y)
plt.xlabel("time(s)")
plt.ylabel("Amplitude")
plt.title("5Hz sine wave")
plt.grid(True)
plt.show()
