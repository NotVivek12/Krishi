import pytest
import joblib
from datetime import datetime, timezone

from api.models import Prediction, SelectionOutcome
from api.services.model_service import ModelArtifactError
from api.services.selection_service import SelectionService


pytestmark = pytest.mark.django_db


def profile():
    return {
        "nitrogen": 90,
        "phosphorus": 42,
        "potassium": 43,
        "temperature": 20.9,
        "humidity": 82,
        "soil_ph": 6.5,
        "rainfall": 202.9,
    }


def test_public_selection_metadata_is_traceable(api_client):
    response = api_client.get("/api/selection/metadata/")
    assert response.status_code == 200
    assert response.data["name"] == "Crop Selection System"
    assert response.data["output_classes"] == 22
    assert len(response.data["features"]) == 7
    assert response.data["source_md5"] == "5e743dd4cf49f84d23a904cd51c9b5b8"
    assert "accuracy" in response.data["evaluation"]
    assert response.data["profile_support_check"]["threshold"] > 0
    assert response.data["prediction_set"]["nominal_marginal_coverage"] == 0.95
    assert len(response.data["model_selection"]["candidates"]) == 5


def test_region_catalog_lists_state_districts_and_snapshot_years(api_client):
    catalog = api_client.get("/api/regions/")
    assert catalog.status_code == 200
    assert "Andhra Pradesh" in catalog.data["states"]
    assert catalog.data["year_max"] == 2015
    districts = api_client.get("/api/regions/?state=andhra%20pradesh")
    assert districts.status_code == 200
    assert "ANANTAPUR" in districts.data["districts"]


def test_selection_ranks_crops_without_storing_anonymous_profile(api_client):
    response = api_client.post("/api/select/", profile(), format="json")
    assert response.status_code == 200
    assert len(response.data["candidates"]) == 3
    assert response.data["selected_crop"] == response.data["candidates"][0]["crop"]
    assert response.data["selected_crop_display"] == response.data["candidates"][0]["display_name"]
    assert response.data["model_version"].startswith("selection-")
    assert response.data["prediction_set"]["nominal_coverage"] == 0.95
    assert response.data["decision_state"] in ("source_supported", "review_needed")
    assert (len(response.data["prediction_set"]["crops"]) == 1) == (
        response.data["decision_state"] == "source_supported"
    )
    assert all(
        first["score"] >= second["score"]
        for first, second in zip(response.data["candidates"], response.data["candidates"][1:])
    )
    assert response.data["selection_id"] is None
    assert Prediction.objects.count() == 0


def test_authenticated_selection_is_saved_to_owned_history(api_client, registered_user):
    response = api_client.post("/api/select/", profile(), format="json")
    assert response.status_code == 200
    record = Prediction.objects.get(id=response.data["selection_id"])
    assert record.user == registered_user
    assert record.model_version == response.data["model_version"]
    assert record.input_data["rainfall"] == 202.9


@pytest.mark.parametrize("field,value", [
    ("soil_ph", 15), ("rainfall", -1), ("temperature", "NaN"),
])
def test_selection_rejects_invalid_inputs(api_client, field, value):
    payload = profile()
    payload[field] = value
    response = api_client.post("/api/select/", payload, format="json")
    assert response.status_code == 400
    assert field in response.data


def test_selection_flags_inputs_outside_reference_range(api_client):
    payload = profile()
    payload["rainfall"] = 285
    response = api_client.post("/api/select/", payload, format="json")
    assert response.status_code == 200
    assert "rainfall" in response.data["outside_reference_range"]


def test_selection_adds_separate_historical_context_without_changing_rank(api_client):
    plain = api_client.post("/api/select/", profile(), format="json")
    payload = {**profile(), "state": "andhra pradesh", "district": "anantapur", "season": "KHARIF"}
    contextual = api_client.post("/api/select/", payload, format="json")
    assert contextual.status_code == 200
    assert contextual.data["candidates"] == plain.data["candidates"]
    evidence = contextual.data["regional_evidence"]
    assert evidence["basis"] == "district"
    assert evidence["district"] == "ANANTAPUR"
    assert evidence["year_max"] == 2015
    assert evidence["crops"][0]["crop"] == contextual.data["selected_crop"]
    assert evidence["crops"][0]["observed"] is True


def test_region_context_rejects_mismatched_district(api_client):
    payload = {**profile(), "state": "Assam", "district": "ANANTAPUR", "season": "Kharif"}
    response = api_client.post("/api/select/", payload, format="json")
    assert response.status_code == 400
    assert "district" in response.data


def test_selection_rejects_malformed_payloads(api_client):
    wrong_shape = api_client.post("/api/select/", [profile()], format="json")
    boolean_value = api_client.post(
        "/api/select/", {**profile(), "nitrogen": True}, format="json"
    )
    assert wrong_shape.status_code == 400
    assert "non_field_errors" in wrong_shape.data
    assert boolean_value.status_code == 400
    assert "nitrogen" in boolean_value.data


def test_selection_rejects_extrapolation_beyond_source_data(api_client):
    payload = profile()
    payload["rainfall"] = 400
    response = api_client.post("/api/select/", payload, format="json")
    assert response.status_code == 400
    assert "Outside the source data range" in str(response.data["rainfall"])


def test_selection_rejects_unsupported_combination_inside_individual_bounds(api_client):
    payload = profile()
    payload["humidity"] = 20
    response = api_client.post("/api/select/", payload, format="json")
    assert response.status_code == 400
    assert "combination of values" in str(response.data["non_field_errors"])


def test_home_serves_selection_workspace(api_client):
    response = api_client.get("/")
    assert response.status_code == 200
    assert b"Crop Selection System" in response.content


def test_corrupt_selection_artifact_fails_readiness(tmp_path):
    artifact = tmp_path / "broken.joblib"
    joblib.dump({"features": ["wrong"]}, artifact)
    service = SelectionService(artifact)
    assert service.healthcheck()["status"] == "unavailable"
    with pytest.raises(ModelArtifactError):
        service.metadata()


def test_empty_calibrated_set_requests_review(tmp_path, settings):
    artifact = joblib.load(settings.SELECTION_MODEL_PATH)
    artifact["prediction_set"]["threshold"] = 0
    path = tmp_path / "strict.joblib"
    joblib.dump(artifact, path)
    result = SelectionService(path).predict(profile())
    assert result["decision_state"] == "review_needed"
    assert result["prediction_set"]["crops"] == []


def outcome_payload(**changes):
    return {
        "planted_crop": "rice", "field_code": "plot-01",
        "soil_measurement_source": "lab_report", "nutrient_unit": "kg_ha",
        "rainfall_period_days": 120, "status": "harvested",
        "sowing_date": "2024-06-15", "harvest_date": "2024-11-20",
        "area_hectares": "1.2500", "harvest_kg": "4200.00",
        "harvest_weight_method": "weighed",
        "consent_for_research": True, **changes,
    }


def test_consented_outcome_can_be_read_updated_and_deleted(api_client, registered_user):
    selection = api_client.post("/api/select/", profile(), format="json")
    Prediction.objects.filter(id=selection.data["selection_id"]).update(
        created_at=datetime(2024, 5, 1, tzinfo=timezone.utc)
    )
    path = f"/api/predictions/{selection.data['selection_id']}/outcome/"
    created = api_client.post(path, outcome_payload(), format="json")
    assert created.status_code == 201
    assert created.data["yield_kg_per_hectare"] == 3360
    assert api_client.get(path).data["status"] == "harvested"
    assert SelectionOutcome.objects.count() == 1
    updated = api_client.post(path, outcome_payload(harvest_kg="4000.00"), format="json")
    assert updated.status_code == 200
    assert updated.data["yield_kg_per_hectare"] == 3200
    assert api_client.delete(path).status_code == 204
    assert SelectionOutcome.objects.count() == 0


def test_outcome_requires_consent_valid_measurements_and_owner(api_client, registered_user, django_user_model):
    selection = api_client.post("/api/select/", profile(), format="json")
    path = f"/api/predictions/{selection.data['selection_id']}/outcome/"
    assert api_client.post(path, outcome_payload(consent_for_research=False), format="json").status_code == 400
    assert "sowing_date" in api_client.post(path, outcome_payload(), format="json").data
    Prediction.objects.filter(id=selection.data["selection_id"]).update(
        created_at=datetime(2024, 5, 1, tzinfo=timezone.utc)
    )
    assert api_client.post(path, outcome_payload(area_hectares="0"), format="json").status_code == 400
    assert api_client.post(path, outcome_payload(harvest_date="2024-01-01"), format="json").status_code == 400
    assert api_client.post(path, outcome_payload(nutrient_unit="made_up"), format="json").status_code == 400
    assert api_client.post(path, outcome_payload(rainfall_period_days=500), format="json").status_code == 400
    assert api_client.post(path, outcome_payload(harvest_weight_method="unknown"), format="json").status_code == 400
    assert SelectionOutcome.objects.count() == 0
    other = django_user_model.objects.create_user(username="other", password="Strong-Passphrase-349!")
    api_client.force_authenticate(user=other)
    assert api_client.post(path, outcome_payload(), format="json").status_code == 404
