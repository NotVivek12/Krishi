const form = document.getElementById('selection-form');
const submitButton = document.getElementById('submit-button');
const errorBox = document.getElementById('form-error');
const fieldNames = ['nitrogen', 'phosphorus', 'potassium', 'soil_ph', 'temperature', 'humidity', 'rainfall'];
const readable = {nitrogen:'nitrogen', phosphorus:'phosphorus', potassium:'potassium', soil_ph:'soil pH', temperature:'temperature', humidity:'humidity', rainfall:'rainfall', state:'state', district:'district', season:'season'};
const stateSelect = document.getElementById('state-select');
const districtSelect = document.getElementById('district-select');
const seasonSelect = document.getElementById('season-select');
let latestResult = null;
let latestProfile = null;

function invalidateResult() {
  if (!latestResult) return;
  latestResult = null;
  latestProfile = null;
  document.getElementById('result-content').hidden = true;
  document.getElementById('result-empty').hidden = false;
}

form.addEventListener('input', invalidateResult);
form.addEventListener('change', invalidateResult);

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function clearError() {
  errorBox.textContent = '';
  errorBox.hidden = true;
}

function setBusy(busy) {
  submitButton.disabled = busy;
  submitButton.querySelector('span').textContent = busy ? 'Matching field profile…' : 'Explore crop matches';
}

function formatModelScore(value) {
  if (value >= 0.99995) return '>0.9999';
  if (value < 0.00005) return '<0.0001';
  return value.toFixed(4);
}

function renderResult(result, profile) {
  latestResult = result;
  latestProfile = profile;
  document.getElementById('result-empty').hidden = true;
  document.getElementById('result-content').hidden = false;
  document.getElementById('selected-crop').textContent = result.selected_crop_display;
  const resultKicker = document.querySelector('#result-content > .result-kicker');
  resultKicker.textContent = result.decision_state === 'source_supported' ? 'CLOSEST DATASET MATCH' : 'RANKED LABEL · REVIEW NEEDED';
  let uncertainty = document.getElementById('uncertainty-status');
  if (!uncertainty) {
    uncertainty = document.createElement('div');
    uncertainty.id = 'uncertainty-status';
    document.querySelector('#result-content > .result-sub').insertAdjacentElement('afterend', uncertainty);
  }
  uncertainty.className = `uncertainty-status ${result.decision_state === 'source_supported' ? 'supported' : 'review'}`;
  const set = result.prediction_set.crops;
  uncertainty.textContent = set.length === 1
    ? `${set[0].display_name} passes the source-data uncertainty check. This does not validate farm suitability.`
    : set.length === 0
      ? 'No crop passed the source-data uncertainty check. Review the measurements before using this ranking.'
      : `Several crops pass the source-data uncertainty check: ${set.map(item => item.display_name).join(', ')}. Compare them locally.`;
  document.getElementById('result-version').textContent = result.model_version.slice(-12);
  const container = document.getElementById('candidates');
  container.replaceChildren();
  for (const candidate of result.candidates) {
    const row = document.createElement('div');
    row.className = 'candidate';
    const heading = document.createElement('div');
    heading.className = 'candidate-heading';
    const crop = document.createElement('strong');
    crop.textContent = `${candidate.rank.toString().padStart(2, '0')}  ${candidate.display_name}`;
    const score = document.createElement('span');
    score.textContent = `Model score ${formatModelScore(candidate.score)}`;
    heading.append(crop, score);
    const track = document.createElement('div');
    track.className = 'candidate-track';
    const fill = document.createElement('div');
    fill.className = 'candidate-fill';
    fill.style.width = `${candidate.score * 100}%`;
    track.append(fill);
    row.append(heading, track);
    container.append(row);
  }
  renderProfileComparison(result.profile_comparison);
  const warning = document.getElementById('range-warning');
  if (result.outside_reference_range.length) {
    warning.textContent = `Outside the dataset's usual range: ${result.outside_reference_range.map(name => readable[name] || name).join(', ')}. Review these values before using the ranking.`;
    warning.hidden = false;
  } else {
    warning.hidden = true;
  }
  renderRegionalEvidence(result.regional_evidence);
  if (window.innerWidth < 760) document.querySelector('.result-card').scrollIntoView({behavior:'smooth', block:'start'});
}

function renderProfileComparison(rows) {
  const container = document.getElementById('profile-comparison');
  container.replaceChildren();
  for (const item of rows) {
    const row = document.createElement('div');
    row.className = `profile-row ${item.position}`;
    const name = document.createElement('strong');
    name.textContent = readable[item.feature] || item.feature;
    const range = document.createElement('span');
    range.textContent = `${item.entered.toFixed(1)} / ${item.crop_profile_p10.toFixed(1)}–${item.crop_profile_p90.toFixed(1)}`;
    const status = document.createElement('b');
    status.textContent = item.position === 'within' ? 'In range' : item.position;
    row.append(name, range, status);
    container.append(row);
  }
}

document.getElementById('copy-result').addEventListener('click', async (event) => {
  if (!latestResult) return;
  const inputs = fieldNames.map(name => `${readable[name]}: ${latestProfile[name]}`).join(', ');
  const candidates = latestResult.candidates.map(item => `${item.rank}. ${item.display_name} (model score ${formatModelScore(item.score)})`).join('\n');
  const region = latestResult.regional_evidence;
  const regionalText = region
    ? `\nHistorical cultivation: ${region.district || region.state}, ${region.season}, records through ${region.year_max}.\n${region.crops.map(item => `${item.display_name}: ${item.observed ? `recorded in ${item.years_observed} years` : 'no matching record'}`).join('\n')}`
    : '';
  const uncertainty = latestResult.prediction_set.crops.length
    ? `Source-data uncertainty check: ${latestResult.prediction_set.crops.map(item => item.display_name).join(', ')}`
    : 'Source-data uncertainty check: no crop passed; review measurements.';
  const summary = `Krishi Crop Selection System\nEntered profile: ${inputs}\nDataset matches:\n${candidates}\n${uncertainty}${regionalText}\n\nModel scores are not chances of harvest success. The uncertainty check applies only to similar augmented-data profiles. Historical records do not establish suitability. Validate soil units, local agronomy and market conditions before planting.\nProfile data: https://figshare.com/articles/dataset/Crop_Recommendation_dataset/26308696\nHistorical source: https://www.data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0\nModel version: ${latestResult.model_version}`;
  const button = event.currentTarget;
  try {
    await navigator.clipboard.writeText(summary);
    button.firstChild.textContent = 'Summary copied ';
  } catch {
    button.firstChild.textContent = 'Copy unavailable ';
  }
  setTimeout(() => { button.firstChild.textContent = 'Copy a plain-language summary '; }, 2500);
});

function renderRegionalEvidence(evidence) {
  const panel = document.getElementById('regional-result');
  panel.hidden = !evidence;
  if (!evidence) return;
  const location = evidence.district || evidence.state;
  document.getElementById('regional-title').textContent = `${location} · ${evidence.season}`;
  const list = document.getElementById('regional-crops');
  list.replaceChildren();
  for (const item of evidence.crops) {
    const row = document.createElement('div');
    row.className = `regional-crop${item.observed ? '' : ' missing'}`;
    const crop = document.createElement('strong');
    crop.textContent = item.display_name;
    const detail = document.createElement('span');
    detail.textContent = item.observed
      ? `Recorded in ${item.years_observed} year${item.years_observed === 1 ? '' : 's'} · last ${item.last_observed_year}`
      : 'No matching record';
    row.append(crop, detail);
    list.append(row);
  }
}

function fillSelect(select, placeholder, values) {
  select.replaceChildren();
  select.add(new Option(placeholder, ''));
  for (const value of values) select.add(new Option(value, value));
  select.disabled = false;
}

async function loadRegions() {
  try {
    const response = await fetch('/api/regions/');
    if (!response.ok) throw new Error();
    const data = await response.json();
    fillSelect(stateSelect, 'Choose state', data.states);
    fillSelect(seasonSelect, 'Choose season', data.seasons);
  } catch {
    document.getElementById('region-help').textContent = 'Historical cultivation data is unavailable. You can still explore crop matches without a place or season.';
    stateSelect.replaceChildren(new Option('Unavailable', ''));
    seasonSelect.replaceChildren(new Option('Unavailable', ''));
  }
}

stateSelect.addEventListener('change', async () => {
  districtSelect.replaceChildren(new Option(stateSelect.value ? 'Loading districts…' : 'Select a state first', ''));
  districtSelect.disabled = true;
  if (!stateSelect.value) return;
  const requestedState = stateSelect.value;
  try {
    const response = await fetch(`/api/regions/?state=${encodeURIComponent(requestedState)}`);
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (stateSelect.value === requestedState) fillSelect(districtSelect, 'All districts', data.districts);
  } catch {
    districtSelect.replaceChildren(new Option('Districts unavailable', ''));
  }
});

loadRegions();

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  clearError();
  if (!form.reportValidity()) return;
  const payload = Object.fromEntries(fieldNames.map(name => [name, Number(form.elements[name].value)]));
  if (stateSelect.value || seasonSelect.value || districtSelect.value) {
    if (!stateSelect.value || !seasonSelect.value) {
      showError('Choose both state and season to add historical context, or leave both blank.');
      return;
    }
    payload.state = stateSelect.value;
    payload.season = seasonSelect.value;
    if (districtSelect.value) payload.district = districtSelect.value;
  }
  setBusy(true);
  try {
    const response = await fetch('/api/select/', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      const field = [...fieldNames, 'state', 'district', 'season'].find(name => data[name]);
      showError(field ? `${readable[field]}: ${data[field].join(' ')}` : (data.detail || data.non_field_errors?.join(' ') || 'Selection could not be completed. Please try again.'));
      return;
    }
    renderResult(data, payload);
  } catch {
    showError('Could not reach the selection service. Check your connection and try again.');
  } finally {
    setBusy(false);
  }
});

document.getElementById('example-button').addEventListener('click', () => {
  invalidateResult();
  const example = {nitrogen:90, phosphorus:42, potassium:43, soil_ph:6.5, temperature:20.9, humidity:82, rainfall:202.9};
  for (const [name, value] of Object.entries(example)) form.elements[name].value = value;
  clearError();
  form.elements.nitrogen.focus();
});

fetch('/api/selection/metadata/')
  .then(response => {if (!response.ok) throw new Error(); return response.json();})
  .then(data => {
    document.getElementById('model-status').textContent = 'READY';
    document.getElementById('metric-accuracy').textContent = `${(data.evaluation.accuracy * 100).toFixed(1)}%`;
    for (const feature of data.features) {
      const input = form.elements[feature.name];
      if (input) {
        input.min = feature.minimum;
        input.max = feature.maximum;
      }
    }
  })
  .catch(() => {
    document.getElementById('model-status').textContent = 'UNAVAILABLE';
  });
