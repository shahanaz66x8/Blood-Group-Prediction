# -*- coding: utf-8 -*-
from django.db import migrations, models


class Migration(migrations.Migration):

    initial = True

    dependencies = [
    ]

    operations = [
        migrations.CreateModel(
            name='PredictionHistory',
            fields=[
                ('id', models.AutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('image_name', models.CharField(help_text='Reference to the uploaded fingerprint image', max_length=255)),
                ('blood_group', models.CharField(help_text='Predicted blood group', max_length=100)),
                ('confidence', models.FloatField(help_text='Prediction confidence in percentage')),
                ('prediction_date', models.DateField(auto_now_add=True)),
                ('prediction_time', models.TimeField(auto_now_add=True)),
            ],
            options={
                'verbose_name': 'Prediction History',
                'verbose_name_plural': 'Prediction History',
                'ordering': ['-prediction_date', '-prediction_time', '-id'],
            },
        ),
    ]
