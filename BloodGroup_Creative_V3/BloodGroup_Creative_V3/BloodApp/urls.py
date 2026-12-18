from django.urls import path
from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("index.html", views.index, name="index"),
    path("register/", views.Register, name="Register"),
    path("RegisterAction", views.RegisterAction, name="RegisterAction"),
    path("login/", views.UserLogin, name="UserLogin"),
    path("UserLogin.html", views.UserLogin, name="UserLogin"),
    path("UserLoginAction", views.UserLoginAction, name="UserLoginAction"),
    path("dashboard/", views.UserScreen, name="UserScreen"),
    path("TrainML", views.TrainML, name="TrainML"),
    path("Predict.html", views.Predict, name="Predict"),
    path("PredictAction", views.PredictAction, name="PredictAction"),
    path("PredictionHistory", views.PredictionHistoryPage, name="PredictionHistory"),
    path("logout/", views.Logout, name="Logout"),
]
