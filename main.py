from Sub_Functions.Read_data import Preprocessing
from Sub_Functions.Analysis import Analysis
from Sub_Functions.Plot import ALL_GRAPH_PLOT

# DB = ["Malayalam"]
DB=["Tamil","Kannada","Malayalam"]
for i in range(len(DB)):
    # Preprocessing(DB[i])
    TP = Analysis(DB[i])
    # TP.COMP_Analysis()
    # TP.PERF_Analysis()

    PL=ALL_GRAPH_PLOT()

    PL.GRAPH_RESULT(DB[i])

# PYTHON 3.8.10

