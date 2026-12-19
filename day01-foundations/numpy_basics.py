import numpy as np

lst=[1,2,3]
arr= np.array([1,2,3])
print(lst*2)
print(arr*2)

print(arr.mean(), arr.max(), arr.std())

print(np.zeros(5))
print(np.arange(0,10,2)) #arranges start stop step
print(np.linspace(0,1,5)) #arranges start stop no. of elements

data=np.arange(10)
print(data[2:5],data[:3],data[-2:])

readings= np.array([0.1, 0.2, 0.9, 0.15, 1.1])
print(readings>0.5)
print(readings[readings>0.5])

table=np.array([[1,2,3],
               [4,5,6]])
print(table.shape)
print(table[:,1])







randoms=np.random.rand(20)
average=randoms.mean()
print(randoms[randoms>average])

