import numpy as np

def initialize_network():
    np.random.seed(42)
    W1 = np.random.uniform(-0.5, 0.5, (2, 2))
    W2 = np.random.uniform(-0.5, 0.5, (2, 2))
    
    b1 = 0.5
    b2 = 0.7
    
    return W1, W2, b1, b2

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1.0 - np.tanh(x)**2

def forward_pass(inputs, W1, W2, b1, b2):
    net_h = np.dot(W1, inputs) + b1
    out_h = tanh(net_h)
    
    net_o = np.dot(W2, out_h) + b2
    out_o = tanh(net_o)
    
    return net_h, out_h, net_o, out_o

def backward_pass(inputs, targets, W1, W2, b1, b2, net_h, out_h, net_o, out_o, learning_rate=0.5):
    error = 0.5 * np.sum((targets - out_o)**2)
    
    dE_dout_o = -(targets - out_o) 
    dout_o_dnet_o = tanh_derivative(net_o)
    delta_o = dE_dout_o * dout_o_dnet_o
    
    dW2 = np.outer(delta_o, out_h)
    
    dE_dout_h = np.dot(W2.T, delta_o)
    dout_h_dnet_h = tanh_derivative(net_h)
    delta_h = dE_dout_h * dout_h_dnet_h
    
    dW1 = np.outer(delta_h, inputs)
    
    W2_new = W2 - learning_rate * dW2
    W1_new = W1 - learning_rate * dW1
    
    return W1_new, W2_new, error

if __name__ == "__main__":
    inputs = np.array([0.05, 0.10])
    targets = np.array([0.01, 0.99])
    
    print("--- Initializing Network ---")
    W1, W2, b1, b2 = initialize_network()
    print("Initial W1:\n", W1)
    print("Initial W2:\n", W2)
    
    print("\n--- Feed Forward ---")
    net_h, out_h, net_o, out_o = forward_pass(inputs, W1, W2, b1, b2)
    print("Network Output (out_o):", out_o)
    
    print("\n--- Backpropagation ---")
    W1_new, W2_new, initial_error = backward_pass(inputs, targets, W1, W2, b1, b2, net_h, out_h, net_o, out_o)
    print("Total Error before update:", initial_error)
    print("Updated W1:\n", W1_new)
    print("Updated W2:\n", W2_new)