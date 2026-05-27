Definition of DropConnect module and associated debug modules are included in My_DropConnect_Modules.py 

	* DropConnect_SharedMask -- The same random mask is shared by all samples in the minibatch

	* DropConnect -- Standard DropConnect module. A random mask is generated for every sample

	* DropInputConnect -- A DropConnect module with random rows of weights mask tensor producing a special case similar to Dropout

	* InspectableDropout -- A modified Dropout module allowing visualize all drop masks


Definition of model types are included in Model_Classes.py

Jupiter Notebook MNIST_Model_Training.ipynb contains the scripts to run training and verification test. Operating instructions:

	# 1. select the model you want to train by uncommenting the corresponding line in the code below; 
	# 2. set the dropout/dropconnect probability p or a sweep over given range of values; 
	# 3. run the code and save the results (accuracy/loss curves, model parameters) for each model and each p value with specified file names.


