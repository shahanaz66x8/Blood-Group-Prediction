from django.db import models

class UserAccount(models.Model):
    name = models.CharField(max_length=120)
    username = models.CharField(max_length=80, unique=True)
    password = models.CharField(max_length=255)
    email = models.EmailField(unique=True)
    phonenumber = models.CharField(max_length=20)

    class Meta:
        ordering = ['-id']

    def __str__(self):
        return self.username


class PredictionHistory(models.Model):
    image_name = models.CharField(max_length=255, help_text="Reference to the uploaded fingerprint image")
    blood_group = models.CharField(max_length=100, help_text="Predicted blood group")
    confidence = models.FloatField(help_text="Prediction confidence in percentage")
    prediction_date = models.DateField(auto_now_add=True)
    prediction_time = models.TimeField(auto_now_add=True)

    class Meta:
        ordering = ['-prediction_date', '-prediction_time', '-id']
        verbose_name = "Prediction History"
        verbose_name_plural = "Prediction History"

    def __str__(self):
        return "%s - %.2f%% (%s %s)" % (
            self.blood_group, self.confidence, self.prediction_date, self.prediction_time
        )
