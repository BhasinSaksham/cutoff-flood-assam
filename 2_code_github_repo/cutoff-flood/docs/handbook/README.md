# Viva handbook source

The numbered text files contain the handbook chapters, from the project rationale through detailed results. [build_master.py](build_master.py) renders the PDF and page previews with Matplotlib and Pillow.

Set `CUTOFF_PROJECT_DIR` to the [saved project data folder](../data_and_outputs.md) and run `python docs/handbook/build_master.py`. The builder uses the saved benchmark tables and figures. Set `CUTOFF_FONT_DIR` to the folder containing Arial, Consolas and Georgia if the fonts are stored outside the default Windows fonts directory. Set `CUTOFF_HANDBOOK_OUT` to choose an output folder.
