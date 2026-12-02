<H3>ENTER YOUR NAME</H3>M.DHANUSH
<H3>ENTER YOUR REGISTER NO.</H3>212225040065
<H3>EX. NO.5</H3>
<H3>DATE:</H3>02.12.2026
<H1 ALIGN =CENTER>Implementation of XOR  using RBF</H1>
<H3>Aim:</H3>
To implement a XOR gate classification using Radial Basis Function  Neural Network.

<H3>Theory:</H3>
<P>Exclusive or is a logical operation that outputs true when the inputs differ.For the XOR gate, the TRUTH table will be as follows XOR truth table </P>

<P>XOR is a classification problem, as it renders binary distinct outputs. If we plot the INPUTS vs OUTPUTS for the XOR gate, as shown in figure below </P>




<P>The graph plots the two inputs corresponding to their output. Visualizing this plot, we can see that it is impossible to separate the different outputs (1 and 0) using a linear equation.
A Radial Basis Function Network (RBFN) is a particular type of neural network. The RBFN approach is more intuitive than MLP. An RBFN performs classification by measuring the input’s similarity to examples from the training set. Each RBFN neuron stores a “prototype”, which is just one of the examples from the training set. When we want to classify a new input, each neuron computes the Euclidean distance between the input and its prototype. Thus, if the input more closely resembles the class A prototypes than the class B prototypes, it is classified as class A ,else class B.
A Neural network with input layer, one hidden layer with Radial Basis function and a single node output layer (as shown in figure below) will be able to classify the binary data according to XOR output.
</P>





<H3>ALGORITHM:</H3>
Step 1: Initialize the input  vector for you bit binary data<Br>
Step 2: Initialize the centers for two hidden neurons in hidden layer<Br>
Step 3: Define the non- linear function for the hidden neurons using Gaussian RBF<br>
Step 4: Initialize the weights for the hidden neuron <br>
Step 5 : Determine the output  function as 
                 Y=W1*φ1 +W1 *φ2 <br>
Step 6: Test the network for accuracy<br>
Step 7: Plot the Input space and Hidden space of RBF NN for XOR classification.

### PROGRAM:
```

import numpy as np
import matplotlib.pyplot as plt


def gaussian_rbf(x, landmark, gamma=1):
    """Gaussian Radial Basis Function using Manhattan Distance."""
    distance = np.sum(np.abs(np.array(x) - np.array(landmark)))
    return np.exp(-gamma * distance**2)


def end_to_end(X1, X2, ys, mu1, mu2):
    """Perform RBF transformation and linear separation."""

    from_1 = [gaussian_rbf(i, mu1) for i in zip(X1, X2)]
    from_2 = [gaussian_rbf(i, mu2) for i in zip(X1, X2)]

    plt.figure(figsize=(13, 5))

    # Original XOR space
    plt.subplot(1, 2, 1)
    plt.scatter([X1[0], X1[3]], [X2[0], X2[3]], label="Class_0")
    plt.scatter([X1[1], X1[2]], [X2[1], X2[2]], label="Class_1")
    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.title("XOR: Linearly Inseparable")
    plt.legend()

    # Transformed RBF space
    plt.subplot(1, 2, 2)
    plt.scatter([from_1[0], from_1[3]], [from_2[0], from_2[3]], label="Class_0")
    plt.scatter([from_1[1], from_1[2]], [from_2[1], from_2[2]], label="Class_1")
    plt.plot([0, 0.95], [0.95, 0], "k--", label="Decision Boundary")
    plt.xlabel("mu1")
    plt.ylabel("mu2")
    plt.title("Transformed Inputs: Linearly Separable")
    plt.legend()

    A = np.array([[i, j, 1] for i, j in zip(from_1, from_2)])
    W = np.linalg.pinv(A).dot(ys)

    print("Model predictions:", np.round(A.dot(W)).astype(int))
    print("True labels:", ys)
    print("Weights:", W)

    return W


def predict_matrix(point, weights, mu1, mu2):
    """Predict class label for a single 2D point."""

    gaussian_rbf_0 = gaussian_rbf(point, mu1)
    gaussian_rbf_1 = gaussian_rbf(point, mu2)

    A = np.array([gaussian_rbf_0, gaussian_rbf_1, 1])

    return int(np.round(A.dot(weights)))


# XOR problem data points
x1 = np.array([0, 0, 1, 1])
x2 = np.array([0, 1, 0, 1])
ys = np.array([0, 1, 1, 0])

# RBF centers
mu1 = np.array([0, 1])
mu2 = np.array([1, 0])

# Train model
w = end_to_end(x1, x2, ys, mu1, mu2)

print("\nTest Predictions:")

for pt in [[0, 0], [0, 1], [1, 0], [1, 1]]:
    print("Input:", pt, "Predicted:", predict_matrix(pt, w, mu1, mu2))
    plt.show()

```



<H3>OUTPUT:</H3>

<img width="1206" height="596" alt="Screenshot 2026-12-02 140437" src="https://github.com/user-attachments/assets/dcdea227-196b-49af-8162-e6bd1d3955c4" />
<br>
<br>
<img width="692" height="233" alt="Screenshot 2026-12-02 140445" src="https://github.com/user-attachments/assets/06c103bd-c545-4e95-bebf-3e1e9918568f" />


<H3>Result:</H3>
Thus , a Radial Basis Function Neural Network is implemented to classify XOR data.








