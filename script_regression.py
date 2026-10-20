from __future__ import division  # floating point division
import csv
import random
import math
import numpy as np

import dataloader as dtl
import regressionalgorithms as algs
import plotfcns
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt


def l2err(prediction,ytest):
    """ l2 error (i.e., root-mean-squared-error) """
    return np.linalg.norm(np.subtract(prediction,ytest))

def l1err(prediction,ytest):
    """ l1 error """
    return np.linalg.norm(np.subtract(prediction,ytest),ord=1) 

def l2err_squared(prediction,ytest):    
    """ l2 error squared """
    return np.square(np.linalg.norm(np.subtract(prediction,ytest)))

def geterror(predictions, ytest):
    # Can change this to other error values
    return l2err(predictions,ytest)/ytest.shape[0]

def rmse(pred, y):
    return np.sqrt(np.mean((pred - y)**2))

def r2score(pred, y):
    return 1 - np.sum((pred - y)**2) / np.sum((y - np.mean(y))**2)


def cross_validate(learner, params, X, y, k=5):
    
    rmses, r2s = [], []
    for train, validate in KFold(n_splits=k, shuffle=True, random_state=0).split(X):
        learner.reset(params)
        learner.learn(X[train], y[train])
        pred = learner.predict(X[validate])
        rmses.append(rmse(pred, y[validate]))
        r2s.append(r2score(pred, y[validate]))

    return np.array(rmses), np.array(r2s)

def epoch_rmse(history, X, y):
    preds = np.dot(X, history.T)
    return np.sqrt(np.mean((preds - y[:, None])**2, axis=0))


if __name__ == '__main__':
    trainsize = 1000
    testsize = 5000
    #numparams = 1
    #numruns = 1
    sdg_stepsize = 0.01
    maxepochs = 50
    epochs = 200

    dataset = dtl.loadcsv('datasets/slice_localization_data.csv')

    

    #print(f"Running on train={trainset[0].shape[0]} and test={testset[0].shape[0]}")
    
    np.random.seed(0)
    trainset, testset = dtl.splitdataset(dataset, trainsize, testsize, featureoffset=1)
    numfeatures = trainset[0].shape[1] - 1

    Xtr, ytr = trainset
    Xte, yte = testset


    L = np.linalg.eigvalsh(np.dot(Xtr.T, Xtr) / Xtr.shape[0])[-1]
    print('L = %.2f, batch GD is stable only for step size < 2/L = %.4f' % (L, 2 / L))
    grid = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    best_step, best_cv = None, np.inf
    print('\n%-10s | 5-fold RMSE (after %d epochs)' % ('step size', epochs))
    for step in grid:
        fold_errs = []
        for train, validate in KFold(n_splits=5, shuffle=True, random_state=0).split(Xtr):
            learner = algs.BatchGDLinearRegression({'stepsize': step, 'epochs': epochs})
            learner.learn(Xtr[train], ytr[train])
            fold_errs.append(rmse(learner.predict(Xtr[validate]), ytr[validate]))
        cv = np.mean(fold_errs)
        print('%-10s | %s' % (step, ('%.3f' % cv) if np.isfinite(cv) and cv < 1e6 else 'diverged'))
        if np.isfinite(cv) and cv < best_cv:
            best_step, best_cv = step, cv
    print('selected batch GD step size: %s' % best_step)
 
    sgd = algs.SGDLinearRegression({'stepsize': sdg_stepsize, 'epochs': epochs, 'seed': 0})
    sgd.learn(Xtr, ytr)
    bgd = algs.BatchGDLinearRegression({'stepsize': best_step, 'epochs': epochs})
    bgd.learn(Xtr, ytr)
 
    sgd_train, sgd_test = epoch_rmse(sgd.weights_history, Xtr, ytr), epoch_rmse(sgd.weights_history, Xte, yte)
    bgd_train, bgd_test = epoch_rmse(bgd.weights_history, Xtr, ytr), epoch_rmse(bgd.weights_history, Xte, yte)
 
    print('\nRMSE v epochs')
    print('epoch | SGD train  SGD test | batch GD train  batch GD test')
    for e in [1, 2, 5, 10, 20, 50, 100, 200]:
        print('%5d | %9.3f %8.3f | %14.3f %13.3f' % (e, sgd_train[e], sgd_test[e], bgd_train[e], bgd_test[e]))
 
    print('\nafter %d epochs: SGD test R2 %.3f, batch GD test R2 %.3f'
          % (epochs, r2score(sgd.predict(Xte), yte), r2score(bgd.predict(Xte), yte)))
 
    x = range(1, epochs + 1)
    plt.plot(x, sgd_train[1:], label='SGD train')
    plt.plot(x, sgd_test[1:], label='SGD test')
    plt.plot(x, bgd_train[1:], label='batch GD train (step %s)' % best_step)
    plt.plot(x, bgd_test[1:], label='batch GD test (step %s)' % best_step)
    plt.xlabel('epochs')
    plt.ylabel('RMSE')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    '''for train, validate in KFold(n_splits = 5, shuffle = True, random_state = 0).split(Xtr):

        learner = algs.SGDLinearRegression({'stepsize': stepsize, 'epochs': maxepochs})
        learner.learn(Xtr[train], ytr[train])
        curves.append(epoch_rmse(learner.weights_history, Xtr[validate], ytr[validate]))
        
    curve = np.mean(curves, axis=0)

    best_ep = int(np.argmin(curve[1:])) + 1
    print('step size %s, epochs chosen by 5-fold: %d (Cross Validation RMSE %.3f)' % (stepsize, best_ep, curve[best_ep]))

    print('\n%-6s | train RMSE | test RMSE | test R2' % 'seed')
    test_rmses, test_r2s = [], []

    for seed in range(5):
        learner = algs.SGDLinearRegression({'stepsize': stepsize, 'epochs': best_ep, 'seed': seed})
        learner.learn(Xtr, ytr)
        pred = learner.predict(Xte)
        test_rmses.append(rmse(pred, yte))
        test_r2s.append(r2score(pred, yte))
        print('%-6d | %10.3f | %9.3f | %7.3f' % (seed, rmse(learner.predict(Xtr), ytr), test_rmses[-1], test_r2s[-1]))
    print('mean   |            | %9.3f | %7.3f   (std %.3f / %.3f)'
          % (np.mean(test_rmses), np.mean(test_r2s), np.std(test_rmses), np.std(test_r2s)))
 
    #ridge = algs.FSLinearRegression({'features': list(range(Xtr.shape[1])), 'regularization': 0.01})
    #ridge.learn(Xtr, ytr)'''

 
    '''lambdas = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    learner = algs.LassoRegrecurves = []ssion()
 
    print('%-8s | %-15s | %-9s | %-9s | %-7s | %s' %
          ('lambda', '5-fold RMSE', 'train RMSE', 'test RMSE', 'test R2', 'nonzero weights'))
    
    for lam in lambdas:
        params = {'regwgt': lam}
        cv_rmse, cv_r2 = cross_validate(learner, params, trainset[0], trainset[1], k=5)

        learner.reset(params)
        learner.learn(trainset[0], trainset[1])
        nonzero = np.sum(np.abs(learner.weights[:-1]) > 1e-8)
 
        print('%-8s | %6.3f +- %5.3f | %10.3f | %9.3f | %7.3f | %d of %d'
              % (lam, cv_rmse.mean(), cv_rmse.std(),
                 rmse(learner.predict(trainset[0]), trainset[1]),
                 rmse(learner.predict(testset[0]), testset[1]),
                 r2score(learner.predict(testset[0]), testset[1]), nonzero, numfeatures))'''

    
    '''regressionalgs = {'Random': algs.Regressor(),
                'Mean': algs.MeanPredictor(),
               # 'FSLinearRegression5': algs.FSLinearRegression({'features': [1,2,3,4,5]}),
               # 'FSLinearRegression50': algs.FSLinearRegression({'features': range(50)}),
             }

    #metaparms = {'Mean': [{}],
    #             'Ridge': [{'features': all_features, 'regularization': lam}
    #                       for lam in [1e-8, 1e-6, 1e-4, 1e-2, 1.0]]}


    for count in [5, 10, 25, 50, 75, 100, 150, 200, 300, numfeatures]:

        features = list(range(count)) + [bias_index]
        regressionalgs['FS' + str(count)] = algs.FSLinearRegression({'features': features})
        regressionalgs['FS' + str(count) + '_pinv'] = algs.FSLinearRegression({'features': features, 'pinv': True})

    for regularization in [1e-8, 1e-6, 1e-4, 1e-2, 1.0]:
        name = 'Ridge_all_lambda_' + format(regularization, '.0e')
        regressionalgs[name] = algs.FSLinearRegression({
            'features': all_features,
            'regularization': regularization,
        })

    numalgs = len(regressionalgs)

    errors = {}
    for learnername in regressionalgs:
        errors[learnername] = np.full((numparams,numruns), np.nan)
        

    #print (trainset[0].shape[0])
    #print('Running on train={0} and test={1}').format(trainset[0].shape[0], testset[0].shape[0])
    #print(f"Running on train={trainset[0].shape[0]} and test={testset[0].shape[0]}")

    # Currently only using 1 parameter setting (the default) and 1 run
    p = 0
    #r = 0
    params = {}
    for r in range(numruns):

        np.random.seed(r)
        trainset, testset = dtl.splitdataset(dataset, trainsize, testsize, featureoffset=1)

        print('Run %d: train=%d, test=%d' % (r, trainset[0].shape[0], testset[0].shape[0]))

    algorithms_set = [
        ('Mean predictor',        algs.MeanPredictor(),      {}),
        ('(from part a) pinv',    algs.FSLinearRegression(), {'features': all_features, 'pinv': True,  'regularization': 0.0}),
        ('Ridge lambda = 0.01',     algs.FSLinearRegression(), {'features': all_features, 'pinv': False, 'regularization': 0.01}),
        ('Ridge lambda = 0.1',      algs.FSLinearRegression(), {'features': all_features, 'pinv': False, 'regularization': 0.1}),
        ('Ridge lambda = 1.0',      algs.FSLinearRegression(), {'features': all_features, 'pinv': False, 'regularization': 1.0}),
        ('Lasso lambda = 0.001',    algs.LassoRegression(), {'features': all_features, 'regularization': 0.001}),
        ('Lasso lambda = 0.01',     algs.LassoRegression(), {'features': all_features, 'regularization': 0.01}),
        ('Lasso lambda = 0.1',      algs.LassoRegression(), {'features': all_features, 'regularization': 0.1}),
        ('Lasso lambda = 1.0',      algs.LassoRegression(), {'features': all_features, 'regularization': 1.0}),
    ]

    print('%-22s | %-15s | %-15s | %-9s | %-7s | %s' % ('', '5-fold RMSE', '5-fold R2', 'test RMSE', 'test R2', 'active'))

    for name, learner, params in algorithms_set:

        cv_rmse, cv_r2 = cross_validate(learner, params, trainset[0], trainset[1], k=5)
        # Reset learner, and give new parameters; currently no parameters to specify
        learner.reset(params)
        #print('Running learner = ' + learnername + ' on parameters ' + str(learner.getparams()))

        # Train model
        learner.learn(trainset[0], trainset[1])
        pred = learner.predict(testset[0])

        # Test model
        train_error = rmse(learner.predict(trainset[0]), trainset[1])
        test_error = rmse(learner.predict(testset[0]), testset[1])
        #predictions = learner.predict(testset[0])
        #error = geterror(testset[1], predictions)
        #print('Error for ' + learnername + ': ' + str(error))
        print('  Train RMSE: ' + str(train_error))
        print('  Test RMSE for ' + learnername + ': ' + str(test_error))
        errors[learnername][p, r] = test_error

    print('\nSummary of test RMSE over %d runs ' % numruns)
    for learnername in regressionalgs:
        e = errors[learnername][p]
        if np.all(np.isnan(e)):
            print('%-22s failed in every run' % learnername)
        else:
            print('%-22s mean %.3f  std %.3f  (%d of %d runs succeeded)'
                  % (learnername, np.nanmean(e), np.nanstd(e), np.sum(~np.isnan(e)), numruns))

        active_features = '-'
        if isinstance(learner, algs.LassoRegression):
            active_features = str(np.count_nonzero(
                np.abs(learner.weights[learner.penalized_mask]) > 1e-8
            ))
        print('%-22s | %6.3f +- %5.3f | %6.3f +- %5.3f | %9.3f | %7.3f | %s'
              % (name, cv_rmse.mean(), cv_rmse.std(), cv_r2.mean(), cv_r2.std(),
                 rmse(pred, testset[1]), r2score(pred, testset[1]), active_features)) '''
                

