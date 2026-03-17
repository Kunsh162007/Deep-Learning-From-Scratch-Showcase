import numpy as np

class CustomMLP:
    """
    Advanced Custom Multi-Layer Perceptron (Neural Network) implemented from scratch.
    Upgrades: 
    - ReLU Activation (Hidden Layer) to solve vanishing gradients.
    - He Initialization for ReLU.
    - Mini-Batch Gradient Descent for faster convergence escaping local minima.
    - L2 Regularization (Weight Decay) to prevent overfitting.
    """
    def __init__(self, input_size, hidden_size, output_size, 
                 learning_rate=0.01, n_iter=1000, batch_size=32, l2_lambda=0.01):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.batch_size = batch_size
        self.l2_lambda = l2_lambda
        
        # He Initialization (specifically optimal for ReLU actiavtions)
        self.W1 = np.random.randn(self.input_size, self.hidden_size) * np.sqrt(2. / self.input_size)
        self.b1 = np.zeros((1, self.hidden_size))
        
        self.W2 = np.random.randn(self.hidden_size, self.output_size) * np.sqrt(2. / self.hidden_size)
        self.b2 = np.zeros((1, self.output_size))
        
        self.loss_history_ = []

    def _relu(self, z):
        return np.maximum(0, z)

    def _relu_derivative(self, z):
        return (z > 0).astype(float)

    def _softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _compute_loss(self, Y_true, Y_pred):
        m = Y_true.shape[0]
        epsilon = 1e-15
        Y_pred = np.clip(Y_pred, epsilon, 1 - epsilon)
        
        # Categorical Cross-Entropy + L2 Regularization penalty
        cross_entropy_loss = -np.sum(Y_true * np.log(Y_pred)) / m
        l2_penalty = (self.l2_lambda / (2 * m)) * (np.sum(np.square(self.W1)) + np.sum(np.square(self.W2)))
        
        return cross_entropy_loss + l2_penalty

    def fit(self, X, y):
        """
        Trains the MLP using Mini-Batch Gradient Descent and Backprop with L2 Weight Decay.
        Expects y to be one-hot encoded.
        """
        m = X.shape[0]
        
        for epoch in range(self.n_iter):
            # Shuffle data for Mini-Batch stochasticity
            permutation = np.random.permutation(m)
            X_shuffled = X[permutation]
            y_shuffled = y[permutation]
            
            epoch_loss = 0
            num_batches = int(np.ceil(m / self.batch_size))
            
            for i in range(0, m, self.batch_size):
                X_batch = X_shuffled[i:i + self.batch_size]
                y_batch = y_shuffled[i:i + self.batch_size]
                batch_m = X_batch.shape[0]
                
                # --- FORWARD PROPAGATION (RELU) ---
                Z1 = np.dot(X_batch, self.W1) + self.b1
                A1 = self._relu(Z1)
                
                Z2 = np.dot(A1, self.W2) + self.b2
                A2 = self._softmax(Z2)
                
                # Accumulate Loss
                batch_loss = self._compute_loss(y_batch, A2)
                epoch_loss += batch_loss
                
                # --- BACKPROPAGATION ---
                dZ2 = A2 - y_batch
                
                # Gradients with L2 Regularization derivative (+ lambda/m * W)
                dW2 = (np.dot(A1.T, dZ2) / batch_m) + ((self.l2_lambda / batch_m) * self.W2)
                db2 = np.sum(dZ2, axis=0, keepdims=True) / batch_m
                
                dA1 = np.dot(dZ2, self.W2.T)
                dZ1 = dA1 * self._relu_derivative(Z1)
                
                dW1 = (np.dot(X_batch.T, dZ1) / batch_m) + ((self.l2_lambda / batch_m) * self.W1)
                db1 = np.sum(dZ1, axis=0, keepdims=True) / batch_m
                
                # --- GRADIENT DESCENT UPDATE ---
                self.W2 -= self.learning_rate * dW2
                self.b2 -= self.learning_rate * db2
                self.W1 -= self.learning_rate * dW1
                self.b1 -= self.learning_rate * db1
            
            # Average loss for the epoch
            avg_epoch_loss = epoch_loss / num_batches
            self.loss_history_.append(avg_epoch_loss)
            
            if epoch % 50 == 0:
                print(f"Epoch {epoch}/{self.n_iter} - Loss: {avg_epoch_loss:.4f}")

    def predict_proba(self, X):
        """Returns the raw Softmax probabilities."""
        Z1 = np.dot(X, self.W1) + self.b1
        A1 = self._relu(Z1)
        Z2 = np.dot(A1, self.W2) + self.b2
        A2 = self._softmax(Z2)
        return A2

    def predict(self, X):
        """Returns the predicted class index."""
        probas = self.predict_proba(X)
        return np.argmax(probas, axis=1)
