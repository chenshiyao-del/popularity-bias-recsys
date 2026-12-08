# Popularity bias in recommenders

Amazon Reviews 2023 data: https://amazon-reviews-2023.github.io/

Please use the link above to download the review and meta datasets for the following categories: Arts_Crafts_and_Sewing, Beauty_and_Personal_Care, and Amazon_Fashion. 

REPORT IS LOCATED IN THE REPO NAMED CS4100 PAPER_ Accuracy vs. Exposure_ Analyzing Popularity Bias in Recommender Systems.pdf

```
pip install -r requirements.txt
python prepare.py (Catagory_name) meta_(Catagory_Name).jsonl   # clean reviews + item metadata
python split.py Catagory_name 2                                # 2-core, leave-last-out split
python run.py Catagory_name 2 model_name                       # mostpop | itemcf | wmf | gru; appends to results.csv
python plot_results.py                                         # Saves the images.
python plot_results.py --csv results.csv --out figures --show  # Saves the images and also opens them.
```
