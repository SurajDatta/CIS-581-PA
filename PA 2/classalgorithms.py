from __future__ import division  # floating point division
import numpy as np
import utilities as utils

class Classifier:
    """
    Generic classifier interface; returns random classification
    Assumes y in {0,1}, rather than {-1, 1}
    """
    
    def __init__( self, params=None ):
        """ Params can contain any useful parameters for the algorithm """
        
    def learn(self, Xtrain, ytrain):
        """ Learns using the traindata """
        
    def predict(self, Xtest):
        probs = np.random.rand(Xtest.shape[0])
        ytest = utils.threshold_probs(probs)
        return ytest

class LinearRegressionClass(Classifier):
    """
    Linear Regression with ridge regularization
    Simply solves (X.T X/t + lambda eye)^{-1} X.T y/t
    """
    def __init__( self, params=None ):
        self.weights = None
        if params is not None and 'regwgt' in params:
            self.regwgt = params['regwgt']
        else:
            self.regwgt = 0.01
        
    def learn(self, Xtrain, ytrain):
        """ Learns using the traindata """
        # Ensure ytrain is {-1,1}
        yt = np.copy(ytrain)
        yt[yt == 0] = -1
        
        # Dividing by numsamples before adding ridge regularization
        # for additional stability; this also makes the
        # regularization parameter not dependent on numsamples
        # if want regularization disappear with more samples, must pass
        # such a regularization parameter lambda/t
        numsamples = Xtrain.shape[0]
        self.weights = np.dot(np.dot(np.linalg.inv(np.add(np.dot(Xtrain.T,Xtrain)/numsamples,self.regwgt*np.identity(Xtrain.shape[1]))), Xtrain.T),yt)/numsamples
        
    def predict(self, Xtest):
        ytest = np.dot(Xtest, self.weights)
        ytest[ytest > 0] = 1     
        ytest[ytest < 0] = 0    
        return ytest
        
class NaiveBayes(Classifier):
    """ Gaussian naive Bayes; need to complete the inherited learn and predict functions """
    
    def __init__( self, params=None ):
        """ Params can contain any useful parameters for the algorithm """
        self.usecolumnones = True
        if params is not None:
            self.usecolumnones = params['usecolumnones']
            
    
class LogitReg(Classifier):
    """ Logistic regression; need to complete the inherited learn and predict functions """

    def __init__( self, params=None ):

        self.weights = None
        self.stepsize = 0.1
        self.regwgt = 0.0
        self.maxiter = 1000
        self.tolerance = 1e-6
        self.sgd = False        # True -> stochastic gradient descent
        self.epochs = 10 

        if params is not None:
            for key in ['stepsize', 'regwgt', 'maxiter', 'tolerance', 'sgd', 'epochs']:
                if key in params:
                    setattr(self, key, params[key])

        self.losses = []
        self.numiters = 0
        self.weighthist = []

    def loss(self, X, y):

        p = utils.sigmoid(np.dot(X, self.weights))
        p = np.clip(p, 1e-12, 1 - 1e-12)

        nll = -np.mean(y*np.log(p) + (1-y)*np.log(1-p))

        return  nll + 0.5*self.regwgt*np.dot(self.weights, self.weights)

    def gradient(self, X, y):

        p = utils.sigmoid(np.dot(X, self.weights))

        return np.dot(X.T, p - y)/X.shape[0] + self.regwgt*self.weights

    def learn(self, Xtrain, ytrain):

        self.weights = np.zeros(Xtrain.shape[1])
        self.losses = [self.loss(Xtrain, ytrain)]

        self.weighthist = []

        if self.sgd:
            self.learn_sgd(Xtrain, ytrain)
            return

        for i in range(self.maxiter):
            self.weights = self.weights - self.stepsize*self.gradient(Xtrain, ytrain)
            self.losses.append(self.loss(Xtrain, ytrain))
            self.numiters = i + 1
            
            #if step size too big -> weights increase, so no point continuing
            if self.losses[-1] > 1e6:
                break
            if abs(self.losses[-2] - self.losses[-1]) < self.tolerance:
                break

    def learn_sgd(self, Xtrain, ytrain):
        #np.random.seed(0)

        numsamples = Xtrain.shape[0]

        for i in range(self.epochs):

            for j in np.random.permutation(numsamples):

                x = Xtrain[j:j+ 1, :]
                p = utils.sigmoid(np.dot(x, self.weights))
                g = np.dot(x.T, p - ytrain[j]) + self.regwgt*self.weights
                self.weights = self.weights - self.stepsize*g

            self.losses.append(self.loss(Xtrain, ytrain))
            self.weighthist.append(np.copy(self.weights))

        self.numiters = self.epochs

    def predict(self, Xtest, weights=None):

        if weights is None:
            weights = self.weights
        
        probs = utils.sigmoid(np.dot(Xtest, weights))
        return utils.threshold_probs(probs)
                        

class NeuralNet(Classifier):
    """ Two-layer neural network; need to complete the inherited learn and predict functions """
    
    def __init__(self, params=None):
        # Number of input, hidden, and output nodes
        # Hard-coding sigmoid transfer for this implementation for simplicity
        self.ni = params['ni']
        self.nh = params['nh']
        self.no = params['no']
        self.transfer = utils.sigmoid
        self.dtransfer = utils.dsigmoid

        # Set step-size
        self.stepsize = 0.01

        # Number of repetitions over the dataset
        self.reps = 5
        
        # Create random {0,1} weights to define features
        self.wi = np.random.randint(2, size=(self.nh, self.ni))
        self.wo = np.random.randint(2, size=(self.no, self.nh))

    def learn(self, Xtrain, ytrain):
        """ Incrementally update neural network using stochastic gradient descent """        
        for reps in range(self.reps):
            for samp in range(Xtrain.shape[0]):
                self.update(Xtrain[samp,:],ytrain[samp])
            
    # Need to implement predict function, since currently inherits the default

    def evaluate(self, inputs):
        """ Including this function to show how predictions are made """
        if inputs.shape[0] != self.ni:
            raise ValueError('NeuralNet:evaluate -> Wrong number of inputs')
        
        # hidden activations
        ah = np.ones(self.nh)
        ah = self.transfer(np.dot(self.wi,inputs))  

        # output activations
        ao = np.ones(self.no)
        ao = self.transfer(np.dot(self.wo,ah))
        
        return (ah, ao)

    def update(self, inp, out):
        """ This function needs to be implemented """    
            
    
