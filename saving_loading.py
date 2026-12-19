import numpy as np

data= np.random.rand(5,3)
np.savetxt("test.cv", data, delimiter=",")  #saves array into a file named test.cv (data is the array)
                                            #delimiter seperates them with a comma

loaded= np.loadtxt("test.cv",delimiter=",")  #reads the file and converts it into a numpy array
print(loaded.shape)                          #returns the dimension of the array
print(np.allclose(data,loaded))              #checks if both arrays are equal



with open("notes.txt", "w") as f:
    f.write("hello\nvibration data\n")

with open("notes.txt") as f:
    print(f.read())