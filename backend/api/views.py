import logging

from django.db import connection
from django.shortcuts import get_object_or_404
from rest_framework import generics, status
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import Prediction, PredictionFeedback, SelectionOutcome
from .serializers import (
    FeedbackSerializer,
    PredictionInputSerializer,
    PredictionSerializer,
    SelectionInputSerializer,
    SelectionOutcomeSerializer,
)
from .services import ModelArtifactError, get_model_service
from .services.selection_service import get_selection_service
from .services.regional_service import RegionalDataError, get_regional_service


logger = logging.getLogger(__name__)


class HealthView(APIView):
    authentication_classes = []
    permission_classes = [AllowAny]
    throttle_classes = []

    def get(self, request):
        checks = {}

        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                cursor.fetchone()
                cursor.execute("SELECT 1 FROM api_selectionoutcome LIMIT 1")
                cursor.fetchall()
            checks["database"] = {"status": "ready"}
        except Exception:
            logger.exception("Database health check failed")
            checks["database"] = {"status": "unavailable"}

        checks["model"] = get_model_service().healthcheck()
        checks["selection_model"] = get_selection_service().healthcheck()
        checks["regional_data"] = get_regional_service().healthcheck()
        # The original synthetic research model is a compatibility endpoint;
        # its availability must not make the primary selection product fail.
        healthy = all(
            checks[name]["status"] == "ready"
            for name in ("database", "selection_model", "regional_data")
        )

        return Response(
            {
                "status": "healthy" if healthy else "unhealthy",
                "checks": checks,
            },
            status=status.HTTP_200_OK
            if healthy
            else status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class ModelMetadataView(APIView):
    permission_classes = [AllowAny]

    def get(self, request):
        try:
            metadata = get_model_service().metadata()
        except ModelArtifactError:
            logger.exception("Model metadata could not be loaded")
            return Response(
                {"detail": "Prediction model is unavailable."},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        return Response(metadata)


class SelectionMetadataView(APIView):
    permission_classes = [AllowAny]

    def get(self, request):
        try:
            return Response(get_selection_service().metadata())
        except ModelArtifactError:
            logger.exception("Selection model metadata could not be loaded")
            return Response(
                {"detail": "Crop selection model is unavailable."},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )


class RegionsView(APIView):
    permission_classes = [AllowAny]

    def get(self, request):
        try:
            return Response(get_regional_service().metadata(request.query_params.get("state")))
        except ValueError as exc:
            return Response({"state": [str(exc)]}, status=status.HTTP_400_BAD_REQUEST)
        except RegionalDataError:
            logger.exception("Historical cultivation data could not be loaded")
            return Response(
                {"detail": "Historical cultivation data is unavailable."},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )


class SelectView(APIView):
    permission_classes = [AllowAny]

    def post(self, request):
        serializer = SelectionInputSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        try:
            result = get_selection_service().predict(
                serializer.validated_data,
                top_k=serializer.validated_data["top_k"],
            )
        except ModelArtifactError:
            logger.exception("Crop selection model is unavailable")
            return Response(
                {"detail": "Crop selection model is unavailable."},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        context = {
            key: serializer.validated_data[key]
            for key in ("state", "season", "district")
            if key in serializer.validated_data
        }
        if context:
            result["regional_evidence"] = get_regional_service().evidence(
                context, result["candidates"]
            )
        else:
            result["regional_evidence"] = None

        prediction = None
        if request.user.is_authenticated:
            prediction = Prediction.objects.create(
                user=request.user,
                input_data={
                    key: value for key, value in serializer.validated_data.items()
                    if key != "top_k"
                },
                predicted_crop=result["selected_crop"],
                confidence=result["candidates"][0]["score"],
                recommendations=result["candidates"],
                model_version=result["model_version"],
            )
        return Response({
            "selection_id": prediction.id if prediction else None,
            **result,
            "created_at": prediction.created_at if prediction else None,
        })


class PredictView(APIView):
    permission_classes = [AllowAny]

    def post(self, request):
        serializer = PredictionInputSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        service = get_model_service()

        try:
            result = service.predict(
                serializer.model_payload(),
                top_k=serializer.validated_data["top_k"],
            )
        except ModelArtifactError:
            logger.exception("Prediction model is unavailable")
            return Response(
                {"detail": "Prediction model is unavailable."},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        user = request.user if request.user.is_authenticated else None
        prediction = Prediction.objects.create(
            user=user,
            input_data={
                key: value
                for key, value in serializer.validated_data.items()
                if key != "top_k"
            },
            predicted_crop=result["predicted_crop"],
            confidence=result["confidence"],
            recommendations=result["recommendations"],
            model_version=result["model_version"],
        )

        return Response(
            {
                "prediction_id": prediction.id,
                **result,
                "created_at": prediction.created_at,
            },
            status=status.HTTP_200_OK,
        )


class PredictionListView(generics.ListAPIView):
    serializer_class = PredictionSerializer
    permission_classes = [AllowAny]

    def get_queryset(self):
        owner = self.request.user if self.request.user.is_authenticated else None
        return Prediction.objects.filter(user=owner).select_related(
            "feedback", "outcome"
        )


class PredictionDetailView(generics.RetrieveAPIView):
    serializer_class = PredictionSerializer
    permission_classes = [IsAuthenticated]
    lookup_url_kwarg = "prediction_id"

    def get_queryset(self):
        return Prediction.objects.filter(user=self.request.user).select_related(
            "feedback", "outcome"
        )


class PredictionFeedbackView(APIView):
    permission_classes = [AllowAny]

    def post(self, request, prediction_id):
        owner = request.user if request.user.is_authenticated else None
        prediction = get_object_or_404(Prediction, id=prediction_id, user=owner)
        serializer = FeedbackSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        feedback, created = PredictionFeedback.objects.update_or_create(
            prediction=prediction,
            defaults={
                "user": owner,
                **serializer.validated_data,
            },
        )
        return Response(
            FeedbackSerializer(feedback).data,
            status=status.HTTP_201_CREATED
            if created
            else status.HTTP_200_OK,
        )


class SelectionOutcomeView(APIView):
    permission_classes = [IsAuthenticated]

    def _prediction(self, request, prediction_id):
        return get_object_or_404(Prediction, id=prediction_id, user=request.user)

    def get(self, request, prediction_id):
        prediction = self._prediction(request, prediction_id)
        outcome = get_object_or_404(
            SelectionOutcome, prediction=prediction, user=request.user
        )
        return Response(SelectionOutcomeSerializer(outcome).data)

    def post(self, request, prediction_id):
        prediction = self._prediction(request, prediction_id)
        if not prediction.model_version.startswith("selection-"):
            return Response(
                {"detail": "Field outcomes apply only to Crop Selection System records."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        serializer = SelectionOutcomeSerializer(
            data=request.data, context={"prediction": prediction}
        )
        serializer.is_valid(raise_exception=True)
        outcome, created = SelectionOutcome.objects.update_or_create(
            prediction=prediction,
            defaults={"user": request.user, **serializer.validated_data},
        )
        return Response(
            SelectionOutcomeSerializer(outcome).data,
            status=status.HTTP_201_CREATED if created else status.HTTP_200_OK,
        )

    def delete(self, request, prediction_id):
        prediction = self._prediction(request, prediction_id)
        outcome = get_object_or_404(
            SelectionOutcome, prediction=prediction, user=request.user
        )
        outcome.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)
