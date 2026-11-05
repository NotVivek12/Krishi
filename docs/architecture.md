# System architecture

```text
Browser form (seven measurements, optional state/district/season)
  -> Django REST validation
  -> source-range and combined-profile support checks
  -> cross-validated classifier -> ranked crop labels + calibrated source-data check
  -> optional regional evidence index -> historical cultivation records
  -> response (authenticated selections and consented outcomes can be saved)
```

The primary model and historical index are independent. Historical records
never alter classifier scores or ranks. This boundary prevents observed
cultivation from being presented as a farm-specific suitability label.

## Main components

| Component | Responsibility |
| --- | --- |
| `frontend/templates/index.html`, `frontend/static/` | Responsive, accessible selection workspace, data limits, source links and copyable summary |
| `backend/api/serializers.py` | Input shape, finite values, source-data range, profile support and location validation |
| `backend/api/services/selection_service.py` | Load versioned model artifact, calculate scores and source-data uncertainty set, compare with per-crop training ranges |
| `backend/api/services/regional_service.py` | Load compact historical index and find exact state/district/season records |
| `ml/train_selection.py` | Check CSV checksum; compare five models on fit rows; calibrate on a separate split; evaluate on an untouched test; publish model and report |
| `ml/build_regional_evidence.py` | Check historical CSV checksum and build mapped aggregation |
| `backend/authentication/`, `backend/api/models.py` | JWT accounts, owned history, feedback and opt-in field outcomes |

The model and index load lazily once per process. Artifact schemas and feature
order are checked before serving. Classifier inference is locked across
threads. `/health/` requires database, selection model and regional index;
its database check also verifies that the outcome migration is applied.
The older synthetic model is reported but is not part of primary readiness.

Anonymous selections are processed without storing their measurements.
Authenticated selections are attached to the requesting user; history and
feedback queries are scoped to that user.
An outcome can be submitted, updated, read or deleted only by the selection
owner. It is explicitly self-reported and not part of automated training.

The previous 12-feature synthetic model remains at `/api/predict/` for
research compatibility. It is separate from the product's seven-feature
selection endpoint and should not be used to claim farm-level performance.

SQLite supports local and single-instance use. A horizontally scaled service
needs a shared database such as PostgreSQL, deployment migrations, monitoring,
and a field validation protocol before operational agronomic claims.
