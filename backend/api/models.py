import uuid

from django.conf import settings
from django.db import models


class Prediction(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="crop_predictions",
    )
    input_data = models.JSONField()
    predicted_crop = models.CharField(max_length=120)
    confidence = models.FloatField()
    recommendations = models.JSONField(default=list)
    model_version = models.CharField(max_length=80)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(
                fields=["user", "-created_at"],
                name="api_pred_user_created_idx",
            ),
        ]

    def __str__(self):
        return f"{self.predicted_crop} ({self.confidence:.1%})"


class PredictionFeedback(models.Model):
    prediction = models.OneToOneField(
        Prediction,
        on_delete=models.CASCADE,
        related_name="feedback",
    )
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="prediction_feedback",
    )
    helpful = models.BooleanField()
    actual_crop = models.CharField(max_length=120, blank=True)
    notes = models.CharField(max_length=500, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Feedback for {self.prediction_id}"


class SelectionOutcome(models.Model):
    """A self-reported field outcome; never an automatically trusted label."""

    class Status(models.TextChoices):
        PLANTED = "planted", "Planted, awaiting harvest"
        HARVESTED = "harvested", "Harvested"
        FAILED = "failed", "Crop failed"

    class SoilSource(models.TextChoices):
        LAB = "lab_report", "Laboratory report"
        SENSOR = "sensor", "Portable sensor"
        ESTIMATE = "estimate", "Estimate"
        UNKNOWN = "unknown", "Unknown"

    class NutrientUnit(models.TextChoices):
        KG_HA = "kg_ha", "kg per hectare"
        MG_KG = "mg_kg", "mg per kg"
        SOURCE_SCALE = "source_scale", "Source dataset scale"
        UNKNOWN = "unknown", "Unknown"

    class HarvestMethod(models.TextChoices):
        WEIGHED = "weighed", "Weighed"
        ESTIMATED = "estimated", "Estimated"
        UNKNOWN = "unknown", "Unknown"

    prediction = models.OneToOneField(
        Prediction, on_delete=models.CASCADE, related_name="outcome"
    )
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE,
        related_name="selection_outcomes",
    )
    planted_crop = models.CharField(max_length=120)
    field_code = models.CharField(max_length=64)
    soil_measurement_source = models.CharField(max_length=12, choices=SoilSource.choices)
    nutrient_unit = models.CharField(max_length=12, choices=NutrientUnit.choices)
    rainfall_period_days = models.PositiveSmallIntegerField(null=True, blank=True)
    status = models.CharField(max_length=12, choices=Status.choices)
    sowing_date = models.DateField()
    harvest_date = models.DateField(null=True, blank=True)
    area_hectares = models.DecimalField(max_digits=10, decimal_places=4)
    harvest_kg = models.DecimalField(max_digits=12, decimal_places=2, null=True, blank=True)
    harvest_weight_method = models.CharField(max_length=12, choices=HarvestMethod.choices)
    consent_for_research = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [models.Index(fields=["status", "created_at"], name="api_outcome_status_idx")]

    def __str__(self):
        return f"{self.planted_crop} outcome for {self.prediction_id}"
