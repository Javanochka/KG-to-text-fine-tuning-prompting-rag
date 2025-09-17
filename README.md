# Fine-Tuning, Prompting and RAG for Knowledge Graph-to-Russian Text Generation. How do these Methods generalise to Out-of-Distribution Data?

This repository is for our paper accepted for INLG 2025. In this paper, we compare three approaches to KG-to-Russian text generation:
- enriching the input of the INTERNO pre-trained encoder-decoder for Russian with lexicalisation of KG entities and properties
- prompting LLMs
- Retrieval Augmented Generation.

We provide the following components:

* Some scripts for Wikipedia texts extraction as well as scripts used to create chunks for RAG.
* The code and additional files to run prompting and RAG models


## Interno model

We run Interno model using their original [code repository](https://github.com/Ivan30003/webnlg_interno)

Our json format needs to be transformed for Interno json format with the script `testsets/transform_our_json_to_interno.py`. To run the model with and without labels (or "link information"), please follow  the Interno instructions in their repository.


## NG-500 test set

The NG-500 test set is [to be] available at [https://webnlghost.loria.fr/](https://webnlghost.loria.fr/). 


## Citation

If you find this repository useful, please cite our paper:

[TODO]

