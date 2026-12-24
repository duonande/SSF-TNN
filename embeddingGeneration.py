import os

#train_rate = 0.05
dim = 64
walk_len = 5
win_size = 3
num_walk = 10

metapaths = ['apa','apcpa','aptpa']#dblp
# metapaths = ['apa','aptpa']#cora
# metapaths = ['apa','apcpa']#aminer

os.makedirs('data-dblp/embeddings_64', exist_ok=True)
for metapath in metapaths:
	metapath = metapath
	input_file = 'data-dblp/metapath/' + metapath + '.txt'
	output_file = 'data-dblp/embeddings_64/' + metapath + '.embedding'

	cmd = 'deepwalk --format edgelist --input ' + input_file + ' --output ' + output_file + \
	      ' --walk-length ' + str(walk_len) + ' --window-size ' + str(win_size) + ' --number-walks '\
	       + str(num_walk) + ' --representation-size ' + str(dim)

	print(cmd)
	os.system(cmd)
