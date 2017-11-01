> "Remember that supervise learning is used when ever we want to predict a certain outcome from a given input, and we have examples of inputs/output pairs. We build a machine learning model from these input/output pairs, which comprise a training set. Our goal is to make accurate predictions for new, never before seen data. Supervise learning often requires human effort to pull the training set, but afterwards automates and often speeds up an otherwise laborious or infeasible task."
_Quoted from Introduction to machine learning in Python_

## Classification and Regression
There are two issues that occur with supervised machine learning problems
### 1. Classification
Classification is the grouping that we place a result in. Formally this is referred to as a _class label_. Classification can either be a binary classification which behaves simlarly to yes/no questions. The other is a multiclass classification which can group into multiple classes (like the iris species from the introduction).

### 2. Regression
The goal for regression is to predict a continuous number (non-discrete). An example of this is shown in the introduction in using features from music to determine how many likes/listens it will have.

## Generalization, Overfitting and Underfitting
And supervise learning we want to build a model that can make accurate predictions on new unseen data. If the model is able to do this we say it is able to generalise from the training set for test set. Sometimes our predictions can be compromised by the quality of our data/models. 

In statistics, a fit refers to how well you approximate a target function.

This is good terminology to use in machine learning, because supervised machine learning algorithms seek to approximate the unknown underlying mapping function for the output variables given the input variables.

Statistics often describe the goodness of fit which refers to measures used to estimate how well the approximation of the function matches the target function.

Some of these methods are useful in machine learning (e.g. calculating the residual errors), but some of these techniques assume we know the form of the target function we are approximating, which is not the case in machine learning.

Overfitting refers to a model that models the training data too well.

Overfitting happens when a model learns the detail and noise in the training data to the extent that it negatively impacts the performance of the model on new data. This means that the noise or random fluctuations in the training data is picked up and learned as concepts by the model. The problem is that these concepts do not apply to new data and negatively impact the models ability to generalize.

Underfitting refers to a model that can neither model the training data nor generalize to new data.

An underfit machine learning model is not a suitable model and will be obvious as it will have poor performance on the training data.

A Good Fit in Machine Learning

Ideally, you want to select a model at the sweet spot between underfitting and overfitting.

![Diagram of Good fit](https://raw.githubusercontent.com/SheldonNunes/Machine-Learning-with-Python/master/Wiki%20Resources/overfitting_underfitting.png)

This is the goal, but is very difficult to do in practice.

To understand this goal, we can look at the performance of a machine learning algorithm over time as it is learning a training data. We can plot both the skill on the training data and the skill on a test dataset we have held back from the training process.

Over time, as the algorithm learns, the error for the model on the training data goes down and so does the error on the test dataset. If we train for too long, the performance on the training dataset may continue to decrease because the model is overfitting and learning the irrelevant detail and noise in the training dataset. At the same time the error for the test set starts to rise again as the model’s ability to generalize decreases.

The sweet spot is the point just before the error on the test dataset starts to increase where the model has good skill on both the training dataset and the unseen test dataset.

There are two additional techniques you can use to help find the sweet spot in practice: resampling methods and a validation dataset.

Overfitting: Good performance on the training data, poor generliazation to other data.
Underfitting: Poor performance on the training data and poor generalization to other data

## K-Nearest Neighbors
The K-Nearest Neighbors (k-NN) algorithm is considered one of the simplest machine learning algorithm. Once the training and test datasets have been stored the algorithm makes a prediction for a new data point, the algorithm finds the closest data points in the training dataset - it's "nearest neighbors"

![](data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBzdGFuZGFsb25lPSJubyI/Pgo8IURPQ1RZUEUgc3ZnIFBVQkxJQyAiLS8vVzNDLy9EVEQgU1ZHIDEuMS8vRU4iCiJodHRwOi8vd3d3LnczLm9yZy9HcmFwaGljcy9TVkcvMS4xL0RURC9zdmcxMS5kdGQiPgo8IS0tIENyZWF0b3I6IGZpZzJkZXYgVmVyc2lvbiAzLjIgUGF0Y2hsZXZlbCA1IC0tPgo8IS0tIENyZWF0aW9uRGF0ZTogU3VuIE1heSAyNyAyMjowNTo1NiAyMDA3IC0tPgo8IS0tIE1hZ25pZmljYXRpb246IDEuMDUwIC0tPgo8c3ZnIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgd2lkdGg9IjMuMWluIiBoZWlnaHQ9IjIuOGluIiB2aWV3Qm94PSIyMTk3IDI0MzMgMzczMSAzMzQ1Ij4KPGcgc3R5bGU9InN0cm9rZS13aWR0aDouMDI1aW47IHN0cm9rZTpibGFjazsgZmlsbDpub25lIj4KPCEtLSBDaXJjbGUgLS0+CjxjaXJjbGUgY3g9IjQxNTciIGN5PSI0Mjk5IiByPSIxMDYiCiBzdHlsZT0iZmlsbDojMDBiMDAwO3N0cm9rZTojMDBiMDAwO3N0cm9rZS13aWR0aDoxNjsiLz4KPCEtLSBDaXJjbGUgLS0+CjxjaXJjbGUgY3g9IjQxNTciIGN5PSI0Mjk5IiByPSIxNDY0Igogc3R5bGU9InN0cm9rZS1kYXNoYXJyYXk6NjIgNjI7c3Ryb2tlOiMwMDAwMDA7c3Ryb2tlLXdpZHRoOjE2OyIvPgo8IS0tIENpcmNsZSAtLT4KPGNpcmNsZSBjeD0iNDE1NyIgY3k9IjQyOTkiIHI9IjgzNSIKIHN0eWxlPSJzdHJva2U6IzAwMDAwMDtzdHJva2Utd2lkdGg6MTY7Ii8+CjwhLS0gTGluZTogYm94IC0tPgo8cmVjdCB4PSIyMjIwIiB5PSI0MjUxIiB3aWR0aD0iMTg4IiBoZWlnaHQ9IjE4OCIgcng9IjAiIApzdHlsZT0ic3Ryb2tlOiMwMDAwZDE7c3Ryb2tlLXdpZHRoOjE2OwpzdHJva2UtbGluZWpvaW46bWl0ZXI7IHN0cm9rZS1saW5lY2FwOmJ1dHQ7CmZpbGw6IzAwMDBkMTsKIi8+CjwhLS0gTGluZTogYm94IC0tPgo8cmVjdCB4PSIyMjIwIiB5PSIzNzc5IiB3aWR0aD0iMTg4IiBoZWlnaHQ9IjE4OCIgcng9IjAiIApzdHlsZT0ic3Ryb2tlOiMwMDAwZDE7c3Ryb2tlLXdpZHRoOjE2OwpzdHJva2UtbGluZWpvaW46bWl0ZXI7IHN0cm9rZS1saW5lY2FwOmJ1dHQ7CmZpbGw6IzAwMDBkMTsKIi8+CjwhLS0gTGluZTogYm94IC0tPgo8cmVjdCB4PSIyMjY3IiB5PSIyNzg3IiB3aWR0aD0iMTg4IiBoZWlnaHQ9IjE4OCIgcng9IjAiIApzdHlsZT0ic3Ryb2tlOiMwMDAwZDE7c3Ryb2tlLXdpZHRoOjE2OwpzdHJva2UtbGluZWpvaW46bWl0ZXI7IHN0cm9rZS1saW5lY2FwOmJ1dHQ7CmZpbGw6IzAwMDBkMTsKIi8+CjwhLS0gTGluZTogYm94IC0tPgo8cmVjdCB4PSIyODM0IiB5PSIzNzc5IiB3aWR0aD0iMTg4IiBoZWlnaHQ9IjE4OCIgcng9IjAiIApzdHlsZT0ic3Ryb2tlOiMwMDAwZDE7c3Ryb2tlLXdpZHRoOjE2OwpzdHJva2UtbGluZWpvaW46bWl0ZXI7IHN0cm9rZS1saW5lY2FwOmJ1dHQ7CmZpbGw6IzAwMDBkMTsKIi8+CjwhLS0gTGluZTogYm94IC0tPgo8cmVjdCB4PSI0MjA0IiB5PSIzMDcwIiB3aWR0aD0iMTg4IiBoZWlnaHQ9IjE4OCIgcng9IjAiIApzdHlsZT0ic3Ryb2tlOiMwMDAwZDE7c3Ryb2tlLXdpZHRoOjE2OwpzdHJva2UtbGluZWpvaW46bWl0ZXI7IHN0cm9rZS1saW5lY2FwOmJ1dHQ7CmZpbGw6IzAwMDBkMTsKIi8+CjwhLS0gTGluZSAtLT4KPHBvbHlnb24gcG9pbnRzPSI0Njc3LDQxNTcKNDQ4OCw0MTU3CjQ1ODIsMzk2OAo0Njc3LDQxNTcKIiBzdHlsZT0ic3Ryb2tlOiNmZjAwMDA7c3Ryb2tlLXdpZHRoOjE2OwpzdHJva2UtbGluZWpvaW46bWl0ZXI7IHN0cm9rZS1saW5lY2FwOmJ1dHQ7CmZpbGw6I2ZmMDAwMDsKIi8+CjwhLS0gTGluZSAtLT4KPHBvbHlnb24gcG9pbnRzPSI0ODY2LDI2NDUKNDY3NywyNjQ1CjQ3NzEsMjQ1Ngo0ODY2LDI2NDUKIiBzdHlsZT0ic3Ryb2tlOiNmZjAwMDA7c3Ryb2tlLXdpZHRoOjE2OwpzdHJva2UtbGluZWpvaW46bWl0ZXI7IHN0cm9rZS1saW5lY2FwOmJ1dHQ7CmZpbGw6I2ZmMDAwMDsKIi8+CjwhLS0gTGluZSAtLT4KPHBvbHlnb24gcG9pbnRzPSI1OTA1LDI5NzYKNTcxNiwyOTc2CjU4MTEsMjc4Nwo1OTA1LDI5NzYKIiBzdHlsZT0ic3Ryb2tlOiNmZjAwMDA7c3Ryb2tlLXdpZHRoOjE2OwpzdHJva2UtbGluZWpvaW46bWl0ZXI7IHN0cm9rZS1saW5lY2FwOmJ1dHQ7CmZpbGw6I2ZmMDAwMDsKIi8+CjwhLS0gTGluZSAtLT4KPHBvbHlnb24gcG9pbnRzPSIzNzc5LDI3NDAKMzU5MCwyNzQwCjM2ODUsMjU1MQozNzc5LDI3NDAKIiBzdHlsZT0ic3Ryb2tlOiNmZjAwMDA7c3Ryb2tlLXdpZHRoOjE2OwpzdHJva2UtbGluZWpvaW46bWl0ZXI7IHN0cm9rZS1saW5lY2FwOmJ1dHQ7CmZpbGw6I2ZmMDAwMDsKIi8+CjwhLS0gTGluZTogYm94IC0tPgo8cmVjdCB4PSIzNDAxIiB5PSI0MjUxIiB3aWR0aD0iMTg4IiBoZWlnaHQ9IjE4OCIgcng9IjAiIApzdHlsZT0ic3Ryb2tlOiMwMDAwZDE7c3Ryb2tlLXdpZHRoOjE2OwpzdHJva2UtbGluZWpvaW46bWl0ZXI7IHN0cm9rZS1saW5lY2FwOmJ1dHQ7CmZpbGw6IzAwMDBkMTsKIi8+CjwhLS0gTGluZSAtLT4KPHBvbHlnb24gcG9pbnRzPSI0NDQwLDQ1MzUKNDI1MSw0NTM1CjQzNDYsNDM0Ngo0NDQwLDQ1MzUKIiBzdHlsZT0ic3Ryb2tlOiNmZjAwMDA7c3Ryb2tlLXdpZHRoOjE2OwpzdHJva2UtbGluZWpvaW46bWl0ZXI7IHN0cm9rZS1saW5lY2FwOmJ1dHQ7CmZpbGw6I2ZmMDAwMDsKIi8+CjwhLS0gVGV4dCAtLT4KPHRleHQgeG1sOnNwYWNlPSJwcmVzZXJ2ZSIgeD0iNDA2NyIgeT0iNDExMCIgc3Ryb2tlPSIjMDA4ZjAwIiBmaWxsPSIjMDA4ZjAwIiAgZm9udC1mYW1pbHk9IlRpbWVzIiBmb250LXN0eWxlPSJub3JtYWwiIGZvbnQtd2VpZ2h0PSJub3JtYWwiIGZvbnQtc2l6ZT0iMjUyIiB0ZXh0LWFuY2hvcj0ic3RhcnQiPj88L3RleHQ+CjwvZz4KPC9zdmc+Cg==)

