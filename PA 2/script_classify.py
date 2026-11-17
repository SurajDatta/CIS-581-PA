from __future__ import division  # floating point division
import csv
import random
import math
import numpy as np
import matplotlib.pyplot as plt

import classalgorithms as algs
 
def splitdataset(dataset, trainsize=500, testsize=300, testfile=None):

    randindices = np.random.choice(dataset.shape[0], trainsize+testsize, replace=False)

    numinputs = dataset.shape[1]-1
    Xtrain = dataset[randindices[0:trainsize],0:numinputs]
    ytrain = dataset[randindices[0:trainsize],numinputs]
    Xtest = dataset[randindices[trainsize:trainsize+testsize],0:numinputs]
    ytest = dataset[randindices[trainsize:trainsize+testsize],numinputs]

    if testfile is not None:
        testdataset = loadcsv(testfile)
        Xtest = dataset[:,0:numinputs]
        ytest = dataset[:,numinputs]        
        
    # Add a column of ones; done after to avoid modifying entire dataset
    Xtrain = np.hstack((Xtrain, np.ones((Xtrain.shape[0],1))))
    Xtest = np.hstack((Xtest, np.ones((Xtest.shape[0],1))))
                              
    return ((Xtrain,ytrain), (Xtest,ytest))

def crossvalidate(param, values, X, y, folds, params=None):

    k = len(folds)

    #folds = np.array_split(np.random.permutation(X.shape[0]), k)
    accs = np.zeros((k, len(values)))

    for i in range(k):
        validx = folds[i]
        trainidx = np.hstack([folds[j] for j in range(k) if j != i])

        for v, val in enumerate(values):

            p = {} if params is None else dict(params)
            p[param] = val

            learner = algs.LogitReg(p)
            learner.learn(X[trainidx], y[trainidx])
            accs[i, v] = getaccuracy(y[validx], learner.predict(X[validx]))

    return accs


def crossvalidate_sdg(stepsizes, X, y, folds, epochs):

    k = len(folds)

    #folds = np.array_split(np.random.permutation(X.shape[0]), k)
    accs = np.zeros((k, len(stepsizes), epochs))

    for i in range(k):
        validx = folds[i]
        trainidx = np.hstack([folds[j] for j in range(k) if j != i])

        for step, eta in enumerate(stepsizes):
            learner = algs.LogitReg({'sgd': True, 'stepsize': eta, 'epochs': epochs})
            learner.learn(X[trainidx], y[trainidx])

            for ep, w in enumerate(learner.weighthist):
                accs[i, step, ep] = getaccuracy(y[validx], learner.predict(X[validx], w))


    return accs
 
def getaccuracy(ytest, predictions):
    correct = 0
    for i in range(len(ytest)):
        if ytest[i] == predictions[i]:
            correct += 1
    return (correct/float(len(ytest))) * 100.0

def loadsusy():
    dataset = np.genfromtxt('susysubset.csv', delimiter=',')
    trainset, testset = splitdataset(dataset)    
    return trainset,testset

def loadmadelon():
    datasettrain = np.genfromtxt('madelon/madelon_train.data', delimiter=' ')
    trainlab = np.genfromtxt('madelon/madelon_train.labels', delimiter=' ')
    trainlab[trainlab==-1] = 0
    trainsetx = np.hstack((datasettrain, np.ones((datasettrain.shape[0],1))))
    trainset = (trainsetx, trainlab)
    
    datasettest = np.genfromtxt('madelon/madelon_valid.data', delimiter=' ')
    testlab = np.genfromtxt('madelon/madelon_valid.labels', delimiter=' ')
    testlab[testlab==-1] = 0
    testsetx = np.hstack((datasettest, np.ones((datasettest.shape[0],1))))
    testset = (testsetx, testlab)
      
    return trainset,testset


def plotepochs(stepsizes, accs_sdg):

    epochs = np.arange(1, accs_sdg.shape[2]+1)
    for s, eta in enumerate(stepsizes):
        plt.plot(epochs, accs_sdg[:, s, :].mean(axis=0), label='step = %g' % eta)

    plt.xlabel('epoch')
    plt.ylabel('5-fold CV accuracy (%)')
    plt.title('SGD: accuracy vs epochs')
    plt.legend()
    plt.show()

def plotstepsizes(stepsizes, accs):

    plt.errorbar(stepsizes, accs.mean(axis=0), yerr=accs.std(axis=0), marker='o', capsize=3)
    plt.xscale('log')
    plt.xlabel('step size')
    plt.ylabel('5-fold CV accuracy (%)')
    plt.title('Batch GD: accuracy vs step size')
    plt.show()

def plotlambdas(lambdas, accs_l2):

    # best step size for each lambda
    best = accs_l2.mean(axis=0).max(axis=1)
    plt.plot(range(len(lambdas)), best, marker='o')
    plt.xticks(range(len(lambdas)), ['%g' % l for l in lambdas])
    plt.xlabel('lambda')
    plt.ylabel('5-fold CV accuracy (%)')
    plt.title('Batch GD + L2: accuracy vs lambda')
    plt.show()

if __name__ == '__main__':

    np.random.seed(481)

    trainset, testset = loadsusy()
    Xtrain, ytrain = trainset
    #trainset, testset = loadmadelon()
    print(f"Running on train={trainset[0].shape[0]} and test={testset[0].shape[0]} samples")

    folds = np.array_split(np.random.permutation(Xtrain.shape[0]), 5)

    print('\na) Batch gradient descent, 5-fold CV over step size')
    stepsizes = [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 4.0]
    accs = crossvalidate('stepsize', stepsizes, Xtrain, ytrain, folds)

    for v, eta in enumerate(stepsizes):
        print(' step size = %-6g cv accuracy = %.2f +/- %.2f' % (eta, accs[:,v].mean(), accs[:,v].std()))

    beststep = stepsizes[np.argmax(accs.mean(axis=0))]
    print(' best step size = %g' % beststep)

    print('\nb) Batch gradient descent + L2, 5-fold CV over lambda')
    lambdas = [0, 0.0001, 0.001, 0.01, 0.1, 1.0]
    accs_l2 = np.zeros((len(folds), len(lambdas), len(stepsizes)))

    for l, lam in enumerate(lambdas):
        accs_l2[:, l, :] = crossvalidate('stepsize', stepsizes, Xtrain, ytrain, folds, {'regwgt': lam})
        s = np.argmax(accs_l2[:, l, :].mean(axis=0))

        print(' lambda = %-6g best step size = %-4g cv accuracy = %.2f +/- %.2f'
              % (lam, stepsizes[s], accs_l2[:, l, s].mean(), accs_l2[:, l, s].std()))

    bestl, bests = np.unravel_index(np.argmax(accs_l2.mean(axis=0)), (len(lambdas), len(stepsizes)))
    bestlambda = lambdas[bestl]
    beststep_l2 = stepsizes[bests]
    
    print(' best lambda = %g (step size %g)' % (bestlambda, beststep_l2))

    print('\nc) Stochastic gradient descent, 5-fold CV over step size and epochs')
    sgdsteps = [0.0001, 0.001, 0.01, 0.1, 1.0]
    maxepochs = 50
    accs_sgd = crossvalidate_sdg(sgdsteps, Xtrain, ytrain, folds, maxepochs)
    curves = accs_sgd.mean(axis=0)

    plateau = curves[:, -10:].mean(axis=1)
    noise = curves[:, -10:].std(axis=1)

    for s, eta in enumerate(sgdsteps):
        print(' step size = %-6g cv accuracy after 1 / 10 / %d epochs = %.2f / %.2f / %.2f   last 10 epochs = %.2f +/- %.2f' % (eta, maxepochs, curves[s,0], curves[s,9], curves[s,-1], plateau[s], noise[s]))

    s = np.argmax(plateau)
    bestsgdstep = sgdsteps[s]

    sgdepochs = int(np.argmax(curves[s] >= plateau[s] - noise[s])) + 1
    print(' best step size = %g, epochs needed = %d' % (bestsgdstep, sgdepochs))

    print('\nTest set results')

    classalgs = {'Random': algs.Classifier(),
                 'Linear Regression': algs.LinearRegressionClass(),
                 'Logistic Regression': algs.LogitReg({'stepsize': beststep}),
                 'Logistic Regression + L2': algs.LogitReg({'stepsize': beststep_l2, 'regwgt': bestlambda}),
                 'Logistic Regression (SGD)': algs.LogitReg({'sgd': True, 'stepsize': bestsgdstep, 'epochs': sgdepochs})
                 }

    '''nnparams = {'ni': trainset[0].shape[1], 'nh': 64, 'no': 1}
    classalgs = {'Random': algs.Classifier(),
                 'Linear Regression': algs.LinearRegressionClass(),
                 'Naive Bayes': algs.NaiveBayes({'usecolumnones': False}),
                 'Naive Bayes Ones': algs.NaiveBayes(),
                 'Logistic Regression': algs.LogitReg(),
                 'Neural Network': algs.NeuralNet(nnparams)
                 }'''
                          
    for learnername, learner in classalgs.items():
        print ('Running learner = ' + learnername)
        # Train model
        learner.learn(trainset[0], trainset[1])
        # Test model
        predictions = learner.predict(testset[0])
        accuracy = getaccuracy(testset[1], predictions)
        print ('Accuracy for ' + learnername + ': ' + str(accuracy))

    plotstepsizes(stepsizes, accs)
    plotlambdas(lambdas, accs_l2)

    plotepochs(sgdsteps, accs_sgd)
