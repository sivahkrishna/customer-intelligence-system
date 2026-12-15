#!/usr/bin/env bash
# Quick regression check of the whole API. Run from the project root, with the server running:
#   bash scripts/smoke_test.sh
API=http://127.0.0.1:8000/api
JSON="Content-Type: application/json"
FAILS=0

expect() {  # usage: expect "label" expected_status curl-arguments...
  local label="$1" want="$2"; shift 2
  local got; got=$(curl -s -o /tmp/smoke.json -w "%{http_code}" "$@")
  if [ "$got" = "$want" ]; then echo "PASS | $label"
  else echo "FAIL | $label | want $want, got $got | $(head -c 160 /tmp/smoke.json)"; FAILS=$((FAILS+1)); fi
}
jget() { python -c "import json; print(json.load(open('/tmp/smoke.json'))$1)"; }
login() { curl -s -X POST "$API/auth/login" -d "username=$1&password=$2" | python -c "import sys,json; print(json.load(sys.stdin)['access_token'])"; }

AUTH="Authorization: Bearer $(login demo_user StrongPass123)"
OTHER="Authorization: Bearer $(login other_user StrongPass456)"
CUSTOMER='{"customer":{"gender":"Female","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":2,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":70.7,"TotalCharges":151.65}}'
{ head -201 data/raw/telco_churn.csv; sed -n '490,492p' data/raw/telco_churn.csv; } | cut -d, -f1-20 > /tmp/sample_customers.csv

echo "--- basics, datasets, cleaning, analytics ---"
expect "health"                    200 "http://127.0.0.1:8000/health"
expect "no token is rejected"      401 "$API/datasets/1"
expect "dataset 1 exists"          200 "$API/datasets/1" -H "$AUTH"
expect "clean"                     200 -X POST "$API/preprocessing/1/clean" -H "$AUTH" -H "$JSON" -d '{}'
expect "cleaning report"           200 "$API/preprocessing/1/report" -H "$AUTH"
expect "analytics overview"        200 "$API/analytics/1/overview" -H "$AUTH"
expect "analytics summary"         200 "$API/analytics/1/summary" -H "$AUTH"
expect "analytics correlation"     200 "$API/analytics/1/correlation" -H "$AUTH"
expect "analytics distributions"   200 "$API/analytics/1/distributions" -H "$AUTH"

echo "--- machine learning ---"
expect "train (2 models, 3 folds)" 201 --max-time 600 -X POST "$API/ml/1/train" -H "$AUTH" -H "$JSON" -d '{"models":["Logistic Regression","Gradient Boosting"],"cv_folds":3}'
MODEL_ID=$(jget "['trained_model']['id']")
expect "train: bad model name"     422 -X POST "$API/ml/1/train" -H "$AUTH" -H "$JSON" -d '{"models":["Nope"]}'
expect "list models"               200 "$API/ml/1/models" -H "$AUTH"
expect "model metrics"             200 "$API/ml/models/$MODEL_ID/metrics" -H "$AUTH"
expect "predict one customer"      200 -X POST "$API/ml/models/$MODEL_ID/predict" -H "$AUTH" -H "$JSON" -d "$CUSTOMER"
expect "predict: missing columns"  400 -X POST "$API/ml/models/$MODEL_ID/predict" -H "$AUTH" -H "$JSON" -d '{"customer":{"tenure":5}}'
expect "predict: bad thresholds"   400 -X POST "$API/ml/models/$MODEL_ID/predict" -H "$AUTH" -H "$JSON" -d '{"customer":{"tenure":5},"low_threshold":0.7,"high_threshold":0.5}'
expect "bulk predict"              200 -X POST "$API/ml/models/$MODEL_ID/bulk-predict" -H "$AUTH" -F "file=@/tmp/sample_customers.csv" -F "save_results=false"
expect "bulk predict (saved)"       200 -X POST "$API/ml/models/$MODEL_ID/bulk-predict" -H "$AUTH" -F "file=@/tmp/sample_customers.csv" -F "save_results=true"
expect "prediction summary"         200 "$API/ml/1/predictions/summary" -H "$AUTH"
expect "prediction summary: model not in dataset" 404 "$API/ml/1/predictions/summary?model_id=999999" -H "$AUTH"
expect "prediction summary: top too big" 422 "$API/ml/1/predictions/summary?top=500" -H "$AUTH"

echo "--- segmentation ---"
expect "segmentation run"          200 -X POST "$API/segmentation/1/run" -H "$AUTH" -H "$JSON" -d '{}'
expect "segmentation summary"      200 "$API/segmentation/1/summary" -H "$AUTH"
expect "seg: unknown feature"      400 -X POST "$API/segmentation/1/run" -H "$AUTH" -H "$JSON" -d '{"features":["tenure","nope"]}'
expect "seg: text feature"         400 -X POST "$API/segmentation/1/run" -H "$AUTH" -H "$JSON" -d '{"features":["tenure","gender"]}'
expect "seg: one feature only"     422 -X POST "$API/segmentation/1/run" -H "$AUTH" -H "$JSON" -d '{"features":["tenure"]}'
expect "seg: k out of range"       422 -X POST "$API/segmentation/1/run" -H "$AUTH" -H "$JSON" -d '{"n_clusters":1}'

echo "--- AI insights ---"
expect "insight provider status"   200 "$API/insights/status" -H "$AUTH"
expect "generate (template)"       200 -X POST "$API/insights/1/generate" -H "$AUTH" -H "$JSON" -d '{"use_ai":false}'
expect "get saved insights"        200 "$API/insights/1" -H "$AUTH"
expect "generate with AI requested" 200 -X POST "$API/insights/1/generate" -H "$AUTH" -H "$JSON" -d '{"use_ai":true}'
expect "AI cooldown"               429 -X POST "$API/insights/1/generate" -H "$AUTH" -H "$JSON" -d '{"use_ai":true}'
expect "template still allowed"    200 -X POST "$API/insights/1/generate" -H "$AUTH" -H "$JSON" -d '{}'

echo "--- ownership: another user must see nothing ---"
expect "other user: dataset"       404 "$API/datasets/1" -H "$OTHER"
expect "other user: analytics"     404 "$API/analytics/1/overview" -H "$OTHER"
expect "other user: train"         404 -X POST "$API/ml/1/train" -H "$OTHER" -H "$JSON" -d '{}'
expect "other user: metrics"       404 "$API/ml/models/$MODEL_ID/metrics" -H "$OTHER"
expect "other user: predict"       404 -X POST "$API/ml/models/$MODEL_ID/predict" -H "$OTHER" -H "$JSON" -d "$CUSTOMER"
expect "other user: segmentation"  404 "$API/segmentation/1/summary" -H "$OTHER"
expect "other user: prediction summary" 404 "$API/ml/1/predictions/summary" -H "$OTHER"
expect "other user: generate insights" 404 -X POST "$API/insights/1/generate" -H "$OTHER" -H "$JSON" -d '{}'
expect "other user: read insights"     404 "$API/insights/1" -H "$OTHER"

echo; echo "$FAILS check(s) failed"