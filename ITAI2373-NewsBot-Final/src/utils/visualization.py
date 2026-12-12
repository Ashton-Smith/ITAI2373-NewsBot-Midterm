from sklearn.metrics import ConfusionMatrixDisplay

def plot_confusion_matrix(y_true, y_pred):
    return ConfusionMatrixDisplay.from_predictions(y_true, y_pred, xticks_rotation=45)
