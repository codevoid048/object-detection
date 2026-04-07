from django.urls import path

from . import views

app_name = "detection"

urlpatterns = [
    path("", views.index, name="index"),
    path("upload/", views.upload, name="upload"),
    path("detect/", views.detect, name="detect"),
    path("results/<uuid:result_id>/", views.results, name="results"),
]