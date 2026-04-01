
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def evaluate(y_true, y_pred):

    print("Accuracy:", accuracy_score(y_true,y_pred))

    print(classification_report(y_true,y_pred))

    print(confusion_matrix(y_true,y_pred))
