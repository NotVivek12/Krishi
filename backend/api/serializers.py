import math
from collections.abc import Mapping

from rest_framework import serializers
from django.utils import timezone

from .exceptions import ModelUnavailable
from .models import Prediction, PredictionFeedback, SelectionOutcome
from .services import ModelArtifactError, get_model_service
from .services.selection_service import get_selection_service
from .services.regional_service import RegionalDataError, get_regional_service


FIELD_ALIASES = {
    "soil": "soil",
    "SOIL": "soil",
    "season": "season",
    "SEASON": "season",
    "sown": "sown",
    "SOWN": "sown",
    "water_source": "water_source",
    "WATER_SOURCE": "water_source",
    "soil_ph": "soil_ph",
    "SOIL_PH": "soil_ph",
    "crop_duration": "crop_duration",
    "cropduration": "crop_duration",
    "CROPDURATION": "crop_duration",
    "temperature": "temperature",
    "temp": "temperature",
    "TEMP": "temperature",
    "water_required": "water_required",
    "WATERREQUIRED": "water_required",
    "relative_humidity": "relative_humidity",
    "RELATIVE_HUMIDITY": "relative_humidity",
    "nitrogen": "nitrogen",
    "N": "nitrogen",
    "phosphorus": "phosphorus",
    "P": "phosphorus",
    "potassium": "potassium",
    "K": "potassium",
    "top_k": "top_k",
    "TOP_K": "top_k",
}

MODEL_FIELD_MAP = {
    "soil": "SOIL",
    "season": "SEASON",
    "sown": "SOWN",
    "water_source": "WATER_SOURCE",
    "soil_ph": "SOIL_PH",
    "crop_duration": "CROPDURATION",
    "temperature": "TEMP",
    "water_required": "WATERREQUIRED",
    "relative_humidity": "RELATIVE_HUMIDITY",
    "nitrogen": "N",
    "phosphorus": "P",
    "potassium": "K",
}


class PredictionInputSerializer(serializers.Serializer):
    soil = serializers.CharField(max_length=120)
    season = serializers.CharField(max_length=30)
    sown = serializers.CharField(max_length=30)
    water_source = serializers.CharField(max_length=30)
    soil_ph = serializers.FloatField(min_value=5.0, max_value=9.0)
    crop_duration = serializers.FloatField(min_value=21.0, max_value=330.0)
    temperature = serializers.FloatField(min_value=5.0, max_value=47.0)
    water_required = serializers.FloatField(min_value=330.0, max_value=2499.8)
    relative_humidity = serializers.FloatField(min_value=15.0, max_value=100.0)
    nitrogen = serializers.FloatField(min_value=20.0, max_value=199.9)
    phosphorus = serializers.FloatField(min_value=20.0, max_value=100.0)
    potassium = serializers.FloatField(min_value=20.0, max_value=149.9)
    top_k = serializers.IntegerField(
        min_value=1,
        max_value=10,
        default=3,
        required=False,
    )

    def to_internal_value(self, data):
        payload = data.dict() if hasattr(data, "dict") else dict(data)
        unknown = sorted(set(payload) - set(FIELD_ALIASES))
        if unknown:
            raise serializers.ValidationError(
                {"non_field_errors": [f"Unknown fields: {', '.join(unknown)}."]}
            )

        normalized = {}
        for supplied_name, value in payload.items():
            canonical_name = FIELD_ALIASES[supplied_name]
            if (
                canonical_name in normalized
                and normalized[canonical_name] != value
            ):
                raise serializers.ValidationError(
                    {
                        canonical_name: [
                            "Conflicting values were supplied for this field."
                        ]
                    }
                )
            normalized[canonical_name] = value
        return super().to_internal_value(normalized)

    def validate(self, attrs):
        try:
            service = get_model_service()
            for api_name in ("soil", "season", "sown", "water_source"):
                model_name = MODEL_FIELD_MAP[api_name]
                attrs[api_name] = service.normalize_category(
                    model_name, attrs[api_name]
                )
        except ValueError as exc:
            raise serializers.ValidationError({api_name: [str(exc)]}) from exc
        except ModelArtifactError as exc:
            raise ModelUnavailable() from exc
        return attrs

    def model_payload(self):
        if not hasattr(self, "validated_data"):
            raise AssertionError("Call is_valid() before model_payload().")
        return {
            model_name: self.validated_data[api_name]
            for api_name, model_name in MODEL_FIELD_MAP.items()
        }


class SelectionInputSerializer(serializers.Serializer):
    nitrogen = serializers.FloatField(min_value=0, max_value=200)
    phosphorus = serializers.FloatField(min_value=0, max_value=200)
    potassium = serializers.FloatField(min_value=0, max_value=250)
    temperature = serializers.FloatField(min_value=-5, max_value=55)
    humidity = serializers.FloatField(min_value=0, max_value=100)
    soil_ph = serializers.FloatField(min_value=0, max_value=14)
    rainfall = serializers.FloatField(min_value=0, max_value=500)
    state = serializers.CharField(max_length=80, required=False, allow_blank=True)
    district = serializers.CharField(max_length=80, required=False, allow_blank=True)
    season = serializers.CharField(max_length=40, required=False, allow_blank=True)
    top_k = serializers.IntegerField(min_value=1, max_value=5, default=3, required=False)

    def to_internal_value(self, data):
        if not isinstance(data, Mapping):
            raise serializers.ValidationError(
                {"non_field_errors": ["Provide a JSON object of field values."]}
            )
        unknown = sorted(set(data) - set(self.fields))
        if unknown:
            raise serializers.ValidationError(
                {"non_field_errors": [f"Unknown fields: {', '.join(unknown)}."]}
            )
        for name in ("nitrogen", "phosphorus", "potassium", "temperature", "humidity", "soil_ph", "rainfall"):
            if isinstance(data.get(name), bool):
                raise serializers.ValidationError({name: ["Enter a number."]})
        return super().to_internal_value(data)

    def validate(self, attrs):
        for name in ("nitrogen", "phosphorus", "potassium", "temperature", "humidity", "soil_ph", "rainfall"):
            value = attrs[name]
            if not math.isfinite(value):
                raise serializers.ValidationError({name: ["Enter a finite number."]})
        try:
            errors = get_selection_service().validate_range(attrs)
        except ModelArtifactError as exc:
            raise ModelUnavailable() from exc
        if errors:
            raise serializers.ValidationError(errors)
        try:
            context, errors = get_regional_service().normalize_context(
                attrs.get("state"), attrs.get("season"), attrs.get("district")
            )
        except RegionalDataError as exc:
            raise ModelUnavailable("Historical cultivation data is unavailable.") from exc
        if errors:
            raise serializers.ValidationError(errors)
        for name in ("state", "district", "season"):
            attrs.pop(name, None)
        attrs.update(context)
        return attrs


class FeedbackSerializer(serializers.ModelSerializer):
    class Meta:
        model = PredictionFeedback
        fields = (
            "helpful",
            "actual_crop",
            "notes",
            "created_at",
            "updated_at",
        )
        read_only_fields = ("created_at", "updated_at")


class SelectionOutcomeSerializer(serializers.ModelSerializer):
    yield_kg_per_hectare = serializers.SerializerMethodField()

    class Meta:
        model = SelectionOutcome
        fields = (
            "planted_crop", "field_code", "soil_measurement_source",
            "nutrient_unit", "rainfall_period_days", "status", "sowing_date", "harvest_date",
            "area_hectares", "harvest_kg", "consent_for_research",
            "harvest_weight_method",
            "yield_kg_per_hectare", "created_at", "updated_at",
        )
        read_only_fields = ("yield_kg_per_hectare", "created_at", "updated_at")

    def validate(self, attrs):
        if not attrs.get("consent_for_research"):
            raise serializers.ValidationError({
                "consent_for_research": ["Explicit research consent is required to submit a field outcome."]
            })
        if attrs["area_hectares"] <= 0:
            raise serializers.ValidationError({"area_hectares": ["Area must be greater than zero."]})
        period = attrs.get("rainfall_period_days")
        if period is not None and not 1 <= period <= 366:
            raise serializers.ValidationError({"rainfall_period_days": ["Enter 1 to 366 days, or omit if unknown."]})
        sowing = attrs["sowing_date"]
        if sowing > timezone.localdate():
            raise serializers.ValidationError({"sowing_date": ["Sowing date cannot be in the future."]})
        prediction = self.context.get("prediction")
        if prediction is not None and sowing < timezone.localtime(prediction.created_at).date():
            raise serializers.ValidationError({
                "sowing_date": ["Sowing must be on or after the selection date for prospective evaluation."]
            })
        status = attrs["status"]
        harvest_date = attrs.get("harvest_date")
        harvest_kg = attrs.get("harvest_kg")
        if status == SelectionOutcome.Status.PLANTED:
            if harvest_date is not None or harvest_kg is not None:
                raise serializers.ValidationError({
                    "harvest_date": ["A planted crop cannot yet have harvest measurements."]
                })
        else:
            if harvest_date is None or harvest_date < sowing or harvest_date > timezone.localdate():
                raise serializers.ValidationError({
                    "harvest_date": ["Enter a harvest date from sowing through today."]
                })
            if status == SelectionOutcome.Status.HARVESTED and (harvest_kg is None or harvest_kg <= 0):
                raise serializers.ValidationError({"harvest_kg": ["Enter a positive measured harvest weight."]})
            if status == SelectionOutcome.Status.HARVESTED and attrs["harvest_weight_method"] == SelectionOutcome.HarvestMethod.UNKNOWN:
                raise serializers.ValidationError({"harvest_weight_method": ["State whether the harvest was weighed or estimated."]})
            if status == SelectionOutcome.Status.FAILED and harvest_kg not in (None, 0):
                raise serializers.ValidationError({"harvest_kg": ["A failed crop cannot have a positive harvest weight."]})
        return attrs

    def get_yield_kg_per_hectare(self, obj):
        if obj.status != SelectionOutcome.Status.HARVESTED or obj.harvest_kg is None:
            return None
        return round(float(obj.harvest_kg / obj.area_hectares), 2)


class PredictionSerializer(serializers.ModelSerializer):
    feedback = FeedbackSerializer(read_only=True)
    outcome = SelectionOutcomeSerializer(read_only=True)

    class Meta:
        model = Prediction
        fields = (
            "id",
            "input_data",
            "predicted_crop",
            "confidence",
            "recommendations",
            "model_version",
            "feedback",
            "outcome",
            "created_at",
        )
