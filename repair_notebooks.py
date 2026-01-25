import json
import os

def create_wordcloud_notebook(file_path):
    print(f"Repairing {file_path}...")
    
    # Define cells for WordCloud analysis
    cells = []
    
    # 1. Header
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Word Cloud Analysis\n",
            "\n",
            "Visualizing the most frequent words in the dataset to understand common themes."
        ]
    })
    
    # 2. Imports
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "from wordcloud import WordCloud\n",
            "\n",
            "print('Libraries imported.')"
        ]
    })
    
    # 3. Load Data
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Load Dataset\n",
            "\n",
            "Loading the reviews dataset."
        ]
    })
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "try:\n",
            "    reviews_df = pd.read_csv(r\"C:\\Reviews.csv\")\n",
            "    print(f\"Dataset loaded: {reviews_df.shape}\")\n",
            "except Exception as e:\n",
            "    print(f\"Error loading dataset: {e}\")\n",
            "    # Fallback for demonstration if file doesn't exist\n",
            "    reviews_df = pd.DataFrame({'Summary': ['Great food', 'Excellent taste', 'Bad quality', 'Good service']})"
        ]
    })
    
    # 4. Data Preparation
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Word Cloud Generation\n",
            "\n",
            "Combining all summaries into a single text string."
        ]
    })
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Combine all summaries, handling NaN values\n",
            "text = \" \".join(str(review) for review in reviews_df.Summary.dropna())"
        ]
    })
    
    # 5. Generate and Plot
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Visualizing the Word Cloud"
        ]
    })
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Create and generate a word cloud image:\n",
            "wordcloud = WordCloud(max_font_size=50, max_words=100, background_color=\"white\").generate(text)\n",
            "\n",
            "# Display the generated image:\n",
            "plt.figure(figsize=(10, 8))\n",
            "plt.imshow(wordcloud, interpolation='bilinear')\n",
            "plt.axis(\"off\")\n",
            "plt.title(\"Word Cloud of Review Summaries\")\n",
            "plt.show()"
        ]
    })
    
    # 6. Conclusion
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Conclusion\n",
            "\n",
            "The word cloud highlights the most prominent words used in review summaries, providing a quick visual overview of customer sentiment and common themes."
        ]
    })
    
    # Create notebook structure
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "version": "3.8.5"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1)
    print(f"Successfully repaired {file_path}")

def reorder_file1(file_path):
    print(f"Reordering {file_path}...")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            notebook = json.load(f)
            
        cells = notebook['cells']
        
        # Helper to check content
        def cell_contains(cell, text):
            source = cell.get('source', [])
            if isinstance(source, list):
                source = "".join(source)
            return text in source

        # Buckets
        descriptive_cells = []
        visual_cells = []
        conclusion_cells = []
        main_flow = []
        
        # Identify indices
        move_indices = set()
        
        for i, cell in enumerate(cells):
            # Identify Descriptive Stats (Unique/Value Counts)
            if cell_contains(cell, "Unique values in each column") or \
               cell_contains(cell, "Value counts for Score") or \
               cell_contains(cell, "Summary of Descriptive Analysis"):
                move_indices.add(i)
                descriptive_cells.append(cell)
            
            # Identify Conclusion
            elif cell_contains(cell, "# Conclusion") or \
                 cell_contains(cell, "summarizes the key findings"):
                move_indices.add(i)
                conclusion_cells.append(cell)
                
        # Main flow without moved cells
        main_flow = [c for i, c in enumerate(cells) if i not in move_indices]
        
        # Find insertion point for Descriptive: Before Visual EDA
        insert_idx = -1
        for i, cell in enumerate(main_flow):
            if cell_contains(cell, "Visual Exploratory Data Analysis (EDA)"):
                insert_idx = i
                break
        
        if insert_idx == -1:
            new_cells = main_flow + descriptive_cells
        else:
            new_cells = main_flow[:insert_idx] + descriptive_cells + main_flow[insert_idx:]
            
        # Append conclusion
        final_cells = new_cells + conclusion_cells
        
        notebook['cells'] = final_cells
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(notebook, f, indent=1)
        print(f"Successfully reordered {file_path}")
        
    except Exception as e:
        print(f"Error reordering File 1: {e}")

if __name__ == "__main__":
    file2_path = r"d:\Users\Admin\Documents\GitHub\FDS\FundamentalOfDataScience\File 2 Perform wordcloud.ipynb"
    file1_path = r"d:\Users\Admin\Documents\GitHub\FDS\FundamentalOfDataScience\File 1 Descriptive and EDA.ipynb"
    
    # 1. Overwrite File 2
    create_wordcloud_notebook(file2_path)
    
    # 2. Reorder File 1
    reorder_file1(file1_path)
