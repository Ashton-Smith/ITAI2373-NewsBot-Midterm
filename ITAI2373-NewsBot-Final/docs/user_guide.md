# User guide
Open the completed notebook in Colab, connect, and run cells in sequence. The notebook downloads public data and pretrained models. After training, call `integrated_newsbot.comprehensive_analysis(text)` to analyze an article or `integrated_newsbot.process_query(query)` to search the indexed corpus. Example query: Find articles about space exploration. Results are model estimates, not verified facts.

## FAQ
If downloads fail, check connectivity and rerun the affected cell. If a model is not fitted, run the training cell first. Translation is limited to English, Spanish and French supported pairs.
