# RAG Blocks creation

First we extract texts from Wikipedia for Russian using `create_wikipedia_passages.py` script. It requires a Wikipedia dump and its index from [the list of dumps](https://dumps.wikimedia.org/). Specifically, one should get a multistream dump to allow proper multiprocessing of the data. The script uses multiple python processes and takes multiple hours before completion. It creates several `.csv` files containing Wikipedia sentences and the titles of pages they are taken from.

Then, we use `unite_rag_blocks.py` script to create different type of blocks if needed. 

The script `pre_encode_texts.py` allows to transform those blocks into embeddings to further create an index of them for RAG.
