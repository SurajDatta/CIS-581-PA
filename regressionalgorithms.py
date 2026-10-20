from __future__ import division  # floating point division
import numpy as np
import math

import utilities as utils

class Regressor:
    """
    Generic regression interface; returns random regressor
    Random regressor randomly selects w from a Gaussian distribution
    """
    
    def __init__( self, params={} ):
        """ Params can contain any useful parameters for the algorithm """
        self.weights = None
        self.params = {}
        
    def reset(self, params):
        """ Can pass parameters to reset with new parameters """
        try:
            utils.update_dictionary_items(self.params,params)
        except AttributeError:
            # Variable self.params does not exist, so not updated
            # Create an empty set of params for future reference
            self.params = {}
        # Could also add re-initialization of weights, so that does not use previously learned weights
        # However, current learn always initializes the weights, so we will not worry about that
        
    def getparams(self):
        return self.params
    
    def learn(self, Xtrain, ytrain):
        """ Learns using the traindata """
        self.weights = np.random.rand(Xtrain.shape[1])

    def predict(self, Xtest):
        """ Most regressors return a dot product for the prediction """        
        ytest = np.dot(Xtest, self.weights)
        return ytest

class RangePredictor(Regressor):
    """
    Random predictor randomly selects value between max and min in training set.
    """
    
    def __init__( self, params={} ):
        """ Params can contain any useful parameters for the algorithm """
        self.min = 0
        self.max = 1
        self.params = {}
                
    def learn(self, Xtrain, ytrain):
        """ Learns using the traindata """
        self.min = np.amin(ytrain)
        self.max = np.amax(ytrain)

    def predict(self, Xtest):
        ytest = np.random.rand(Xtest.shape[0])*(self.max-self.min) + self.min
        return ytest
        
class MeanPredictor(Regressor):
    """
    Returns the average target value observed; a reasonable baseline
    """
    def __init__( self, params={} ):
        self.mean = None
        
    def learn(self, Xtrain, ytrain):
        """ Learns using the traindata """
        self.mean = np.mean(ytrain)
        
    def predict(self, Xtest):
        return np.ones((Xtest.shape[0],))*self.mean
        

class FSLinearRegression(Regressor):
    """
    Linear Regression with feature selection
    """
    def __init__( self, params={} ):
        self.weights = None
        self.params = {'features': [1,2,3,4,5], 'pinv': False, 'regularization': 0.0}
        self.reset(params)    
        
    def learn(self, Xtrain, ytrain):
        """ Learns using the traindata """
        # Dividing by numsamples before adding ridge regularization
        # to make the regularization parameter not dependent on numsamples
        numsamples = Xtrain.shape[0]
        Xless = Xtrain[:,self.params['features']]

        XtX = np.dot(Xless.T, Xless)
        regularization = float(self.params['regularization'])
        if regularization < 0:
            raise ValueError('regularization is non-negative')

        if regularization > 0:
            penalty = np.eye(Xless.shape[1])
            intercept_indices = np.flatnonzero(np.all(Xless == 1, axis=0))
            penalty[intercept_indices, intercept_indices] = 0
            Xty = np.dot(Xless.T, ytrain)

            self.weights = np.linalg.solve(
                XtX / numsamples + regularization * penalty,
                Xty / numsamples,
            )
            
            return

        if self.params['pinv']:
            self.weights = np.dot(np.dot(np.linalg.pinv(XtX), Xless.T),ytrain)
        else:
            self.weights = np.dot(np.dot(np.linalg.inv(XtX), Xless.T),ytrain)
        
    def predict(self, Xtest):
        Xless = Xtest[:,self.params['features']]        
        ytest = np.dot(Xless, self.weights)       
        return ytest


class LassoRegression(Regressor):

    def __init__(self, params={}):

        self.weights = None

        self.params = {'regwgt': 0.01, 'maxiter': 2000, 'tol': 1e-6}

        self.reset(params)

    @staticmethod
    def soft_threshold(rho, lam):
        return np.sign(rho) * np.maximum(np.abs(rho) - lam, 0.0)

    def learn(self, Xtrain, ytrain):

        m, n = Xtrain.shape
        lam = self.params['regwgt']

        colsq = np.sum(Xtrain**2, axis=0) / m
        weight = np.zeros(n)
        residual = ytrain.astype(float).copy()

        for it in range(self.params['maxiter']):
            maxchange = 0.0

            for j in range(n):
                if colsq[j] == 0:
                    continue
                xj = Xtrain[:, j]
                rho = np.dot(xj, residual) / m + colsq[j] * weight[j]

                if j == n - 1:
                    weight_new = rho / colsq[j]
                else:
                    weight_new = self.soft_threshold(rho, lam) / colsq[j]

                delta = weight_new - weight[j]

                if delta != 0.0:
                    residual -= delta * xj
                    weight[j] = weight_new
                    maxchange = max(maxchange, abs(delta))

            if maxchange < self.params['tol']:
                break

        self.weights = weight
        self.feature_indices = np.arange(n)

    def predict(self, Xtest):
        return np.dot(Xtest[:, self.feature_indices], self.weights)


class SGDLinearRegression(Regressor):

    def __init__( self, params={} ):
        self.weights = None
        self.params = {'stepsize': 0.01, 'epochs': 50, 'seed': 0}
        self.weights_history = None
        self.reset(params)
 
    def learn(self, Xtrain, ytrain):
        m, n = Xtrain.shape

        rng = np.random.RandomState(self.params['seed'])
        weights = np.zeros(n)
        history = [weights.copy()]

        for epoch in range(self.params['epochs']):
            for i in rng.permutation(m):
                xi = Xtrain[i]
                weights = weights - self.params['stepsize'] * (np.dot(xi, weights) - ytrain[i]) * xi

            history.append(weights.copy())
            
        self.weights = weights
        self.weights_history = np.array(history)

class BatchGDLinearRegression(Regressor):

    def __init__( self, params={} ):
        self.weights = None
        self.params = {'stepsize': 0.01, 'epochs': 200}
        self.weights_history = None
        self.reset(params)
 
    def learn(self, Xtrain, ytrain):
        m, n = Xtrain.shape
        weights = np.zeros(n)
        history = [weights.copy()]

        with np.errstate(over='ignore', invalid='ignore'):

            for epoch in range(self.params['epochs']):
                gradient = np.dot(Xtrain.T, np.dot(Xtrain, weights) - ytrain) / m
                weights = weights - self.params['stepsize'] * gradient
                history.append(weights.copy())

        self.weights = weights
        self.weights_history = np.array(history)