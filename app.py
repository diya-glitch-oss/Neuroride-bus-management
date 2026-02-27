import os
import secrets
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_from_directory
from datetime import datetime
import json
from collections import defaultdict

import qrcode
from PIL import Image

# --- ML IMPORTS ---
import joblib
from math import radians, sin, cos, sqrt, atan2
import pandas as pd
# --- END ML IMPORTS ---

# --- External API Imports ---
from twilio.rest import Client
import openrouteservice.client as ors_client
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# --- Configuration ---
# It's crucial to set these environment variables for security and functionality.
# For production deployment, generate strong, random keys and store API keys securely.
#
# Example for setting environment variables (e.g., in your terminal before running app.py):
# export FLASK_SECRET_KEY='your_super_secret_key_generated_with_secrets.token_hex(24)'
# export TWILIO_ACCOUNT_SID='ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'
# export TWILIO_AUTH_TOKEN='your_twilio_auth_token'
# export TWILIO_PHONE_NUMBER='+1234567890' # Your Twilio phone number in E.164 format
# export ORS_API_KEY='your_openrouteservice_api_key'
# export ADMIN_USERNAME='admin'
# export ADMIN_PASSWORD='secure_admin_password'

FLASK_SECRET_KEY = os.environ.get('FLASK_SECRET_KEY', secrets.token_hex(24)) # Generates a new one if not set
TWILIO_ACCOUNT_SID = os.environ.get('TWILIO_ACCOUNT_SID', "AC5b3060a673f3fb4ce6baa33243e4dbfc") # Placeholder, move to env var in prod
TWILIO_AUTH_TOKEN = os.environ.get('TWILIO_AUTH_TOKEN', "72ba3909d5a76455bca0e90c0dd44d8f") # Placeholder, move to env var in prod
TWILIO_PHONE_NUMBER = os.environ.get('TWILIO_PHONE_NUMBER', "+14847997834") # Placeholder, move to env var in prod
ORS_API_KEY = os.environ.get('ORS_API_KEY') # This one should absolutely be set as an environment variable

ADMIN_USERNAME = os.environ.get('ADMIN_USERNAME', 'admin')
ADMIN_PASSWORD = os.environ.get('ADMIN_PASSWORD', 'adminpass')

# Email configuration (optional alternative to SMS)
EMAIL_ENABLED = os.environ.get('EMAIL_ENABLED', 'false').lower() == 'true'
EMAIL_SERVER = os.environ.get('EMAIL_SERVER', 'smtp.gmail.com')
EMAIL_PORT = int(os.environ.get('EMAIL_PORT', '587'))
EMAIL_USERNAME = os.environ.get('EMAIL_USERNAME', '')
EMAIL_PASSWORD = os.environ.get('EMAIL_PASSWORD', '')
EMAIL_FROM = os.environ.get('EMAIL_FROM', '')

# --- Initialize Flask App ---
app = Flask(__name__)
app.config['SECRET_KEY'] = FLASK_SECRET_KEY
app.config['UPLOAD_FOLDER'] = 'static/qr_codes'
app.jinja_env.add_extension('jinja2.ext.do')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- Debug logging for configuration issues ---
print(f"[CONFIG] Flask Secret Key: {'Set' if FLASK_SECRET_KEY else 'Not Set'}")
print(f"[CONFIG] Twilio Account SID: {'Set' if TWILIO_ACCOUNT_SID else 'Not Set'}")
print(f"[CONFIG] Twilio Auth Token: {'Set' if TWILIO_AUTH_TOKEN else 'Not Set'}")
print(f"[CONFIG] Twilio Phone Number: {'Set' if TWILIO_PHONE_NUMBER else 'Not Set'}")
print(f"[CONFIG] ORS API Key: {'Set' if ORS_API_KEY else 'Not Set'}")
print(f"[CONFIG] Admin Username: {'Set' if ADMIN_USERNAME else 'Not Set'}")
print(f"[CONFIG] Admin Password: {'Set' if ADMIN_PASSWORD else 'Not Set'}")

# --- Initialize Twilio Client ---
twilio_client = None
if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN and TWILIO_PHONE_NUMBER:
    try:
        twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        print("[TWILIO] Twilio client initialized successfully.")
    except Exception as e:
        print(f"[TWILIO] Error initializing Twilio client: {e}. Check your Twilio credentials.")
else:
    print("[TWILIO] Twilio credentials not fully set. SMS functionality will be disabled.")

def check_twilio_status():
    """Check Twilio account status and return information about SMS capabilities."""
    if not twilio_client:
        return {
            'status': 'disabled',
            'message': 'Twilio not configured',
            'can_send_sms': False
        }
    
    try:
        # Get account information
        account = twilio_client.api.accounts(TWILIO_ACCOUNT_SID).fetch()
        
        # Check if it's a trial account
        is_trial = account.status == 'trial'
        
        # Get today's message count (approximate)
        today = datetime.now().strftime('%Y-%m-%d')
        messages = twilio_client.messages.list(date_sent_after=today)
        message_count = len(messages)
        
        # Trial accounts have a 9 message daily limit
        daily_limit = 9 if is_trial else float('inf')
        remaining_messages = max(0, daily_limit - message_count)
        
        return {
            'status': 'active',
            'is_trial': is_trial,
            'message_count': message_count,
            'daily_limit': daily_limit,
            'remaining_messages': remaining_messages,
            'can_send_sms': remaining_messages > 0,
            'message': f'Trial account: {message_count}/{daily_limit} messages used today'
        }
    except Exception as e:
        return {
            'status': 'error',
            'message': f'Error checking Twilio status: {str(e)}',
            'can_send_sms': False
        }

def send_email_notification(to_email, subject, message_body):
    """Send email notification as an alternative to SMS."""
    if not EMAIL_ENABLED or not all([EMAIL_USERNAME, EMAIL_PASSWORD, EMAIL_FROM]):
        return False, "Email not configured"
    
    try:
        # Create message
        msg = MIMEMultipart()
        msg['From'] = EMAIL_FROM
        msg['To'] = to_email
        msg['Subject'] = subject
        
        # Add body to email
        msg.attach(MIMEText(message_body, 'plain'))
        
        # Create SMTP session
        server = smtplib.SMTP(EMAIL_SERVER, EMAIL_PORT)
        server.starttls()
        server.login(EMAIL_USERNAME, EMAIL_PASSWORD)
        
        # Send email
        text = msg.as_string()
        server.sendmail(EMAIL_FROM, to_email, text)
        server.quit()
        
        return True, "Email sent successfully"
    except Exception as e:
        return False, f"Failed to send email: {str(e)}"

# --- Initialize OpenRouteService Client ---
ors_cl = None
if ORS_API_KEY:
    try:
        ors_cl = ors_client.Client(key=ORS_API_KEY)
        print("OpenRouteService client initialized successfully.")
    except Exception as e:
        print(f"Error initializing OpenRouteService client: {e}. Check your ORS_API_KEY.")
else:
    print("OpenRouteService API key not set. Map routing and accurate ETA will be disabled.")

# --- Initialize Machine Learning Model ---
eta_model = None
ML_MODEL_PATH = 'eta_prediction_model.joblib'
try:
    if os.path.exists(ML_MODEL_PATH):
        eta_model = joblib.load(ML_MODEL_PATH)
        print(f"ETA Prediction ML model loaded successfully from {ML_MODEL_PATH}.")
    else:
        print(f"ETA Prediction ML model not found at {ML_MODEL_PATH}. Please run 'train_model.py' first to train and save the model.")
except Exception as e:
    print(f"Error loading ETA Prediction ML model: {e}")

# --- In-memory Data Store (Replace with a proper database in a real application) ---
# This list will hold student dictionaries. In a production app, use a database (SQL, NoSQL, etc.)
# Each student dict should have: 'id', 'name', 'destination_address', 'phone', 'registration_time',
# 'lat', 'lon', 'eta', 'chosen_stop_id'.
students = [
    {
        'id': 101,
        'name': 'Aaryan Sharma',
        'destination_address': 'Saharanpur Road, Dehradun',
        'phone': '+919999999991',
        'email': 'aaryan@example.com',
        'registration_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'lat': 30.3450,
        'lon': 78.0750,
        'eta': '15',
        'chosen_stop_id': 'stop1'
    },
    {
        'id': 102,
        'name': 'Ishita Verma',
        'destination_address': 'Patel Nagar, Dehradun',
        'phone': '+919999999992',
        'email': 'ishita@example.com',
        'registration_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'lat': 30.3500,
        'lon': 78.0600,
        'eta': '12',
        'chosen_stop_id': 'stop3'
    },
    {
        'id': 103,
        'name': 'Rahul Negi',
        'destination_address': 'Mehuwala, Dehradun',
        'phone': '+919999999993',
        'email': 'rahul@example.com',
        'registration_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'lat': 30.3500,
        'lon': 78.0800,
        'eta': '21',
        'chosen_stop_id': 'stop5'
    }
]
next_student_id = 104

# Bus starting location (Graphic Era Hill University, Dehradun)
# ORS API typically expects coordinates as [longitude, latitude]
# Leaflet (and often internal storage) expects [latitude, longitude]
BUS_START_LOCATION_ORS = [78.0702, 30.3423] # Approximate GEHU coordinates (LON, LAT)
BUS_START_LOCATION_LEAFLET = [30.3423, 78.0702] # Approximate GEHU coordinates (LAT, LON)

# --- Define Predefined Bus Routes for each Stop ---
# Each route is an ordered list of significant waypoints (addresses)
# The first waypoint should ideally be the bus start, the last is the end of the line for that route.
BUS_ROUTES = {
    "stop1": {
        "name": "Stop 1: GEHU to Raipur Road Route",
        "description": "Covers areas including Saharanpur Rd, Mehuwala, Baronwala, Chakrata Rd, Raipur Road.",
        "waypoints": [
            {"address": "Graphic Era Hill University", "lat": 30.3423, "lon": 78.0702},
            {"address": "Saharanpur Road, Dehradun", "lat": 30.3450, "lon": 78.0750},
            {"address": "Mehuwala, Dehradun", "lat": 30.3500, "lon": 78.0800},
            {"address": "Raipur Road, Dehradun", "lat": 30.3550, "lon": 78.0850}
        ]
    },
    "stop2": {
        "name": "Stop 2: GEHU to Clement Town Route",
        "description": "Covers areas including Clement Town, Clock Tower, Sahastradhara Rd.",
        "waypoints": [
            {"address": "Graphic Era Hill University", "lat": 30.3423, "lon": 78.0702},
            {"address": "Clement Town, Dehradun", "lat": 30.3400, "lon": 78.0650},
            {"address": "Clock Tower, Dehradun", "lat": 30.3350, "lon": 78.0600},
            {"address": "Clement Town, Dehradun", "lat": 30.3300, "lon": 78.0550}
        ]
    },
    "stop3": {
        "name": "Stop 3: GEHU to Pitthuwala Route",
        "description": "Covers areas including ISBT Road, Patel Nagar, Pitthuwala.",
        "waypoints": [
            {"address": "Graphic Era Hill University", "lat": 30.3423, "lon": 78.0702},
            {"address": "ISBT Road, Dehradun", "lat": 30.3450, "lon": 78.0650},
            {"address": "Patel Nagar, Dehradun", "lat": 30.3500, "lon": 78.0600},
            {"address": "Pitthuwala, Dehradun", "lat": 30.3550, "lon": 78.0550}
        ]
    },
    "stop4": {
        "name": "Stop 4: GEHU to Shimla Bypass Road Route",
        "description": "Direct route to Shimla Bypass Road via Patel Nagar.",
        "waypoints": [
            {"address": "Graphic Era Hill University", "lat": 30.3423, "lon": 78.0702},
            {"address": "Patel Nagar, Dehradun", "lat": 30.3450, "lon": 78.0650},
            {"address": "Shimla Bypass Road, Dehradun", "lat": 30.3500, "lon": 78.0600}
        ]
    },
    "stop5": {
        "name": "Stop 5: GEHU to Mehuwala Route",
        "description": "Direct route to Mehuwala via Saharanpur Road.",
        "waypoints": [
            {"address": "Graphic Era Hill University", "lat": 30.3423, "lon": 78.0702},
            {"address": "Saharanpur Road, Dehradun", "lat": 30.3450, "lon": 78.0750},
            {"address": "Mehuwala, Dehradun", "lat": 30.3500, "lon": 78.0800}
        ]
    }
}

# Add this after BUS_ROUTES definition:
STOP_NAME_TO_COORDS = {}
for stop_id, route in BUS_ROUTES.items():
    for wp in route['waypoints']:
        STOP_NAME_TO_COORDS[wp['address'].strip().lower()] = (wp['lat'], wp['lon'])

# --- Helper Functions ---

def generate_qr_code(data, filename):
    """Generates a QR code and saves it to the static folder."""
    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        box_size=10,
        border=4,
    )
    qr.add_data(data)
    qr.make(fit=True)

    img = qr.make_image(fill_color="black", back_color="white")
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    try:
        img.save(filepath)
        print(f"QR code '{filename}' saved successfully to {filepath}")
        return filename
    except Exception as e:
        print(f"Error saving QR code '{filename}': {e}")
        return None

def get_coordinates_from_address(address):
    """Uses ORS Pelias search to get coordinates (lat, lon) for an address.
    Returns lat, lon, error_message (or None if successful).
    """
    if not ors_cl:
        return None, None, "OpenRouteService client not initialized. Cannot geocode."
    try:
        # Bias results towards Dehradun (approximate center for focus_point)
        focus_point_dehradun = [78.0322, 30.3165] # [lon, lat] for Dehradun
        geocode_result = ors_cl.pelias_search(text=address, focus_point=focus_point_dehradun)
        if geocode_result and geocode_result['features']:
            lon, lat = geocode_result['features'][0]['geometry']['coordinates']
            return lat, lon, None # Return as (lat, lon) for consistency with Leaflet/internal storage
        return None, None, "Address not found by OpenRouteService."
    except Exception as e:
        error_msg = f"ORS Geocoding Error for '{address}': {type(e).__name__}: {e}"
        print(error_msg)
        if "403 Forbidden" in str(e): return None, None, "ORS Forbidden. Check API Key validity/usage limits."
        if "429 Too Many Requests" in str(e): return None, None, "ORS Rate Limit Exceeded. Try again later."
        return None, None, error_msg


def get_ors_route_data(ors_waypoints):
    """
    Fetches route polyline and duration from ORS for a list of ORS-formatted waypoints.
    ors_waypoints: List of [lon, lat] coordinate pairs.
    Returns polyline in Leaflet format ([lat, lon]), total duration in minutes, and error.
    """
    if not ors_cl:
        return None, None, "OpenRouteService client not initialized. Cannot get route."
    if len(ors_waypoints) < 2:
        return None, None, "Not enough waypoints for a route (at least 2 required)."

    try:
        route_directions = ors_cl.directions(
            locations=ors_waypoints,
            profile='driving-car',
            format='geojson',
            attributes=['way_points', 'segments']
        )

        if route_directions and 'features' in route_directions and route_directions['features']:
            duration_seconds = route_directions['features'][0]['properties']['summary']['duration']
            eta_minutes = int(duration_seconds / 60)
            
            polyline_coords_leaflet = []
            for coord in route_directions['features'][0]['geometry']['coordinates']:
                polyline_coords_leaflet.append([coord[1], coord[0]]) # Convert [lon, lat] to [lat, lon] for Leaflet
            
            return polyline_coords_leaflet, eta_minutes, None
        
        return None, None, "No route found by OpenRouteService for the given points."
    except Exception as e:
        error_msg = f"ORS Directions Error: {type(e).__name__}: {e}"
        print(error_msg)
        if "403 Forbidden" in str(e): return None, None, "ORS Forbidden. Check API Key validity/usage limits."
        if "429 Too Many Requests" in str(e): return None, None, "ORS Rate Limit Exceeded. Try again later."
        return None, None, error_msg

# --- ML ETA Prediction Helper ---
def predict_ml_eta(start_coords_ors, end_coords_ors, current_datetime):
    """
    Predicts ETA using the loaded ML model.
    Requires distance, hour, and day_of_week as features.
    Returns predicted ETA in minutes and an error message (or None).
    """
    if eta_model is None:
        return None, "ML model not loaded. Cannot predict ETA."

    R = 6371 # Radius of Earth in kilometers (for Haversine formula)

    # Convert coordinates from [lon, lat] (ORS) to radians for Haversine formula
    lat1, lon1 = radians(start_coords_ors[1]), radians(start_coords_ors[0])
    lat2, lon2 = radians(end_coords_ors[1]), radians(end_coords_ors[0])

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    # Haversine formula to calculate distance between two points on Earth
    a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    distance_km = R * c

    hour = current_datetime.hour
    day_of_week = current_datetime.weekday() # Monday=0, Sunday=6

    try:
        # Create a DataFrame for prediction, ensuring column names match training data
        features_input = pd.DataFrame([[distance_km, hour, day_of_week]],
                                      columns=['distance_km', 'hour', 'day_of_week'])
        
        predicted_eta = int(eta_model.predict(features_input)[0])
        # Ensure ETA is not negative (e.g., if model predicts very small negative numbers)
        return max(0, predicted_eta), None
    except Exception as e:
        return None, f"ML Prediction Error: {e}"

# --- Function to get map data for a specific predefined bus route ---
def get_map_data_for_predefined_route(stop_id, students_on_route):
    """
    Generates map data for a specific bus route identified by stop_id.
    Includes waypoints as markers and the full route polyline.
    `students_on_route`: List of student dictionaries assigned to this route,
                          used to place student-specific markers on the map.
    """
    print(f"[MAP] Generating map data for stop_id: {stop_id}")
    print(f"[MAP] Available BUS_ROUTES keys: {list(BUS_ROUTES.keys())}")
    
    if stop_id not in BUS_ROUTES:
        print(f"[MAP] Error: stop_id '{stop_id}' not found in BUS_ROUTES.")
        return None

    route_config = BUS_ROUTES[stop_id]
    print(f"[MAP] Route config name: {route_config['name']}")
    print(f"[MAP] Route config description: {route_config['description']}")
    
    waypoints = route_config["waypoints"]
    print(f"[MAP] Number of waypoints: {len(waypoints)}")
    
    # Collect coordinates for ORS request and Leaflet polyline
    ors_coords_for_route_polyline = []
    leaflet_route_waypoints_markers = []

    for i, waypoint in enumerate(waypoints):
        lat, lon = waypoint["lat"], waypoint["lon"]
        print(f"[MAP] Waypoint {i}: {waypoint['address']} at ({lat}, {lon})")
        ors_coords_for_route_polyline.append([lon, lat])
        
        marker_type = "waypoint"
        if i == 0:
            marker_type = "start"
        elif i == len(waypoints) - 1:
            marker_type = "end"
        
        leaflet_route_waypoints_markers.append({
            "id": f"waypoint_{i}",
            "name": f"Route Point: {waypoint['address']}",
            "latitude": lat,
            "longitude": lon,
            "type": marker_type
        })

    # Prepare student markers data
    leaflet_student_markers_data = []
    current_time = datetime.now()
    print(f"[MAP] Processing {len(students_on_route)} students for route")
    
    for student in students_on_route:
        print(f"[MAP] Processing student: {student.get('name', 'Unknown')} - Destination: {student.get('destination_address', 'Unknown')}")
        if student.get('lat') is not None and student.get('lon') is not None:
            student_ors_coords = [student['lon'], student['lat']]
            print(f"[MAP] Student coordinates: ({student['lat']}, {student['lon']})")
            
            # Calculate ETA using ML model or ORS
            ml_predicted_eta, ml_error = predict_ml_eta(BUS_START_LOCATION_ORS, student_ors_coords, current_time)
            
            student_eta_str = 'N/A'
            if ml_predicted_eta is not None:
                student_eta_str = f"{ml_predicted_eta}"
                print(f"[MAP] ML ETA for {student.get('name')}: {ml_predicted_eta} minutes")
            else:
                _, ors_eta_minutes, ors_error = get_ors_route_data([BUS_START_LOCATION_ORS, student_ors_coords])
                if ors_eta_minutes is not None:
                    student_eta_str = f"{ors_eta_minutes} (ORS Fallback)"
                    print(f"[MAP] ORS ETA for {student.get('name')}: {ors_eta_minutes} minutes")
                else:
                    student_eta_str = f'N/A (Error: {ml_error or ors_error or "Unknown"})'
                    print(f"[MAP] ETA calculation failed for {student.get('name')}: {ml_error or ors_error}")

            # Update student's ETA in the original list
            student['eta'] = student_eta_str
            # Ensure latitude/longitude fields are always present
            latitude = student['lat'] if student.get('lat') is not None else 0
            longitude = student['lon'] if student.get('lon') is not None else 0
            leaflet_student_markers_data.append({
                "id": str(student['id']),
                "name": student['name'],
                "destination": student['destination_address'],
                "latitude": latitude,
                "longitude": longitude,
                "lat": latitude,
                "lon": longitude,
                "eta": student_eta_str
            })
        else:
            print(f"[MAP] Student {student.get('name')} has no coordinates")

    # Get route geometry and ETA
    full_route_geometry = None
    total_route_eta_minutes = None
    route_error = None

    if len(ors_coords_for_route_polyline) >= 2:
        print(f"[MAP] Getting ORS route data for {len(ors_coords_for_route_polyline)} waypoints")
        full_route_geometry, total_route_eta_minutes, route_error = get_ors_route_data(ors_coords_for_route_polyline)
        if route_error:
            print(f"[MAP] Route error: {route_error}")
        else:
            print(f"[MAP] Route ETA: {total_route_eta_minutes} minutes")
    else:
        route_error = "Not enough waypoints for route polyline calculation."
        print(f"[MAP] Error for route {stop_id}: {route_error}")
    
    # Prepare map data structure
    map_data = {
        "bus_location": BUS_START_LOCATION_LEAFLET,
        "stops": leaflet_student_markers_data,
        "routes": [{
            "id": stop_id,
            "name": route_config["name"],
            "description": route_config["description"],
            "start_coords": (leaflet_route_waypoints_markers[0]["latitude"], leaflet_route_waypoints_markers[0]["longitude"]),
            "end_coords": (leaflet_route_waypoints_markers[-1]["latitude"], leaflet_route_waypoints_markers[-1]["longitude"]),
            "path": full_route_geometry,
            "color": 'blue',
            "optimized": False,
            "eta": f"{total_route_eta_minutes} min (ORS Route)" if total_route_eta_minutes is not None else (route_error or "Error")
        }],
        "selected_stop_id": stop_id
    }

    # Print for debugging
    print(f"[MAP] Generated {len(leaflet_student_markers_data)} student markers")
    print(f"[MAP] Final map data structure created successfully")
    return map_data


# --- Flask Routes ---

@app.route('/')
def index():
    """Home page with QR code for registration and navigation links."""
    registration_url = url_for('register_student', _external=True)
    print(f"Generated QR code URL for registration: {registration_url}")
    qr_filename = generate_qr_code(registration_url, 'register_qr.png')
    
    return render_template('index.html', qr_filename=qr_filename)

@app.route('/register', methods=['GET', 'POST'])
def register_student():
    """Student registration form."""
    global students, next_student_id
    if request.method == 'POST':
        student_name = request.form['student_name']
        destination_address = request.form['destination_address']
        phone = request.form['phone']
        email = request.form.get('email', '').strip()  # Optional email field
        chosen_stop_id = request.form.get('chosen_stop_id') # Get the chosen stop ID from the form

        if not student_name or not destination_address or not phone or not chosen_stop_id:
            flash('All fields including "Choose Bus Stop" are required!', 'error')
            return redirect(url_for('register_student'))

        # Basic phone number validation for E.164 format (starts with +, min 8 digits after +, max 16 digits)
        if not phone.startswith('+') or not (8 <= len(phone) <= 16) or not phone[1:].isdigit():
            flash('Please enter a valid phone number including country code (e.g., +919876543210).', 'error')
            return redirect(url_for('register_student'))

        lat, lon = None, None
        geocode_error_msg = ""
        if ors_cl:
            lat_result, lon_result, err = get_coordinates_from_address(destination_address)
            if lat_result is not None:
                lat = lat_result
                lon = lon_result
            else:
                geocode_error_msg = err
        else:
            geocode_error_msg = "OpenRouteService not initialized. Cannot geocode address."
            
        new_student = {
            'id': next_student_id,
            'name': student_name,
            'destination_address': destination_address,
            'phone': phone,
            'email': email,  # Add email to student data
            'registration_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'lat': lat, # Stores the geocoded latitude
            'lon': lon, # Stores the geocoded longitude
            'eta': 'Calculating...', # Initial ETA status
            'chosen_stop_id': chosen_stop_id # Store the chosen bus stop ID
        }
        students.append(new_student)
        next_student_id += 1
        
        # Send SMS confirmation via Twilio
        if twilio_client and TWILIO_PHONE_NUMBER:
            # Check SMS status before attempting to send
            sms_status = check_twilio_status()
            
            if not sms_status['can_send_sms']:
                if sms_status['status'] == 'active' and sms_status['remaining_messages'] == 0:
                    # Try email as fallback if available
                    if email and EMAIL_ENABLED:
                        stop_name_for_email = BUS_ROUTES.get(chosen_stop_id, {}).get('name', 'your selected stop')
                        email_subject = "NeuroRide Registration Confirmation"
                        email_body = f"Hi {student_name},\n\nYour registration for bus service to {destination_address} via {stop_name_for_email} is confirmed. We will notify you about bus updates!\n\nBest regards,\nNeuroRide Team"
                        
                        email_success, email_result = send_email_notification(email, email_subject, email_body)
                        if email_success:
                            flash(f'Student {student_name} registered successfully! Email confirmation sent to {email}.', 'success')
                        else:
                            flash(f'Student {student_name} registered successfully! SMS and email failed: {email_result}.', 'warning')
                    else:
                        flash(f'Student {student_name} registered successfully! SMS not sent - daily limit reached ({sms_status["message"]}).', 'warning')
                else:
                    flash(f'Student {student_name} registered successfully! SMS not sent - {sms_status["message"]}.', 'warning')
            else:
                try:
                    # Ensure the chosen_stop_id exists in BUS_ROUTES before trying to access its 'name'
                    stop_name_for_sms = BUS_ROUTES.get(chosen_stop_id, {}).get('name', 'your selected stop')
                    message_body = f"NeuroRide: Hi {student_name}, your registration for bus service to {destination_address} via {stop_name_for_sms} is confirmed. We will notify you about bus updates!"
                    message = twilio_client.messages.create(
                        body=message_body,
                        from_=TWILIO_PHONE_NUMBER,
                        to=phone
                    )
                    print(f"Confirmation SMS sent to {student_name} ({phone}): SID={message.sid}")
                    flash(f'Confirmation SMS sent to {student_name}! ({sms_status["remaining_messages"]-1} messages remaining today)', 'success')
                except Exception as e:
                    error_msg = str(e)
                    if "exceeded the 9 daily messages limit" in error_msg or "63038" in error_msg:
                        print(f"Twilio daily message limit exceeded for {student_name} ({phone})")
                        # Try email as fallback
                        if email and EMAIL_ENABLED:
                            stop_name_for_email = BUS_ROUTES.get(chosen_stop_id, {}).get('name', 'your selected stop')
                            email_subject = "NeuroRide Registration Confirmation"
                            email_body = f"Hi {student_name},\n\nYour registration for bus service to {destination_address} via {stop_name_for_email} is confirmed. We will notify you about bus updates!\n\nBest regards,\nNeuroRide Team"
                            
                            email_success, email_result = send_email_notification(email, email_subject, email_body)
                            if email_success:
                                flash(f'Student {student_name} registered successfully! SMS limit reached, but email confirmation sent to {email}.', 'success')
                            else:
                                flash(f'Student {student_name} registered successfully! SMS and email failed: {email_result}.', 'warning')
                        else:
                            flash(f'Student {student_name} registered successfully! SMS not sent due to daily message limit. Please check your Twilio account.', 'warning')
                    elif "Unable to create record" in error_msg:
                        print(f"Twilio account issue for {student_name} ({phone}): {error_msg}")
                        flash(f'Student {student_name} registered successfully! SMS not sent due to Twilio account restrictions.', 'warning')
                    else:
                        print(f"Failed to send confirmation SMS to {student_name} ({phone}): {error_msg}")
                        flash(f'Student {student_name} registered successfully! SMS failed: {error_msg}', 'warning')
        else:
            flash('Twilio SMS is not configured or credentials incomplete. No confirmation SMS sent.', 'warning')

        if geocode_error_msg:
            flash(f'Student {student_name} registered. Warning: Could not fully geocode address: {geocode_error_msg}. Map data might be inaccurate.', 'warning')
        else:
            flash(f'Student {student_name} registered successfully!', 'success')
            
        return redirect(url_for('register_student'))
    
    # Pass BUS_ROUTES to the template for the dropdown
    return render_template('register.html', bus_routes=BUS_ROUTES)


# --- NEW ADMIN DASHBOARD ROUTE (REPLACE THE OLD ONE) ---
@app.route('/admin_dashboard', methods=['GET', 'POST'])
def admin_dashboard():
    """Admin dashboard for managing students and sending notifications."""
    if not session.get('admin_logged_in'):
        flash('Please login to access the admin dashboard.', 'warning')
        return redirect(url_for('admin_login'))

    global students # Ensure we can modify the global students list

    if request.method == 'POST':
        if 'delete' in request.form:
            student_id_to_delete = int(request.form['student_id'])
            # Filter out the student to be deleted in-place
            students[:] = [s for s in students if s['id'] != student_id_to_delete]
            flash(f'Signal connection for ID {student_id_to_delete} terminated.', 'error')
        elif 'notify_all' in request.form:
            notification_message = request.form['notification_message']
            if not notification_message:
                flash('Notification message cannot be empty.', 'error')
            elif not twilio_client:
                flash('Twilio SMS not enabled. Check credentials.', 'error')
            elif not TWILIO_PHONE_NUMBER:
                flash('Twilio Phone Number is not set.', 'error')
            else:
                sent_count = 0
                failed_numbers = []
                limit_exceeded = False
                for student in students:
                    try:
                        message = twilio_client.messages.create(
                            body=notification_message,
                            from_=TWILIO_PHONE_NUMBER,
                            to=student['phone']
                        )
                        print(f"Message sent to {student['name']} ({student['phone']}): SID={message.sid}")
                        sent_count += 1
                    except Exception as e:
                        error_msg = str(e)
                        if "exceeded the 9 daily messages limit" in error_msg or "63038" in error_msg:
                            print(f"Twilio daily message limit exceeded for {student['name']} ({student['phone']})")
                            limit_exceeded = True
                            break  # Stop sending more messages since limit is reached
                        elif "Unable to create record" in error_msg:
                            print(f"Twilio account issue for {student['name']} ({student['phone']}): {error_msg}")
                            failed_numbers.append(f"{student['phone']} (account issue)")
                        else:
                            print(f"Failed to send message to {student['name']} ({student['phone']}): {error_msg}")
                            failed_numbers.append(student['phone'])
                
                if limit_exceeded:
                    flash(f'Daily SMS limit reached. Only {sent_count} messages sent. Please upgrade your Twilio account or wait until tomorrow.', 'error')
                elif sent_count > 0:
                    flash(f'Successfully sent notification to {sent_count} student(s)!', 'success')
                if failed_numbers:
                    flash(f'Failed to send to: {", ".join(failed_numbers)}. Check phone numbers and Twilio logs.', 'error')
                if sent_count == 0 and not failed_numbers and not limit_exceeded:
                    flash('No students to send notifications to.', 'info')

        return redirect(url_for('admin_dashboard'))

    # Group students by their chosen stop for display in admin dashboard
    students_by_stop = defaultdict(list)
    for student in students:
        stop_id = student.get('chosen_stop_id', 'unknown')
        students_by_stop[stop_id].append(student)
    
    # Get SMS status for admin dashboard
    sms_status = check_twilio_status()
    
    return render_template('admin_dashboard.html', 
                         students=students,
                         students_by_stop=students_by_stop, 
                         bus_routes=BUS_ROUTES,
                         sms_status=sms_status,
                         now=datetime.now(),
                         has_students=bool(students))


@app.route('/driver_dashboard')
def driver_dashboard():
    """
    Driver dashboard displaying a specific bus route map and student details
    for students assigned to that route.
    """
    print(f"[DRIVER] Driver dashboard accessed")
    print(f"[DRIVER] Total students in system: {len(students)}")
    print(f"[DRIVER] Available BUS_ROUTES: {list(BUS_ROUTES.keys())}")
    
    # --- IMPROVED: Try geocoding, then known stop name, then last waypoint ---
    for student in students:
        lat = student.get('lat')
        lon = student.get('lon')
        if lat is None or lon is None:
            print(f"[DRIVER] Student {student.get('name')} missing coordinates, attempting geocoding")
            # Try to geocode the address
            lat_result, lon_result, err = get_coordinates_from_address(student['destination_address'])
            if lat_result is not None and lon_result is not None:
                student['lat'] = lat_result
                student['lon'] = lon_result
                print(f"[DRIVER] Geocoded {student.get('name')} to ({lat_result}, {lon_result})")
            else:
                # Try to match known stop names (case-insensitive)
                addr_key = student['destination_address'].strip().lower()
                if addr_key in STOP_NAME_TO_COORDS:
                    student['lat'], student['lon'] = STOP_NAME_TO_COORDS[addr_key]
                    print(f"[DRIVER] Used known stop coordinates for {student['name']} at {student['destination_address']}")
                else:
                    # As a last resort, use the last waypoint of the route
                    stop_id = student.get('chosen_stop_id')
                    if stop_id in BUS_ROUTES:
                        last_waypoint = BUS_ROUTES[stop_id]['waypoints'][-1]
                        student['lat'] = last_waypoint['lat']
                        student['lon'] = last_waypoint['lon']
                        student['destination_address'] = last_waypoint['address']
                        print(f"[DRIVER] Used last route waypoint for {student['name']}: {last_waypoint['address']}")
                    else:
                        # Final fallback: GEHU location
                        student['lat'], student['lon'] = BUS_START_LOCATION_LEAFLET
                        print(f"[DRIVER] Final fallback used for {student['name']}: GEHU")
    
    # Get the selected stop ID from the URL query parameters, default to "stop1"
    selected_stop_id = request.args.get('stop_id', 'stop1')
    print(f"[DRIVER] Selected stop_id from URL: {selected_stop_id}")

    # Ensure the selected stop ID is valid. If not, fallback to a default.
    if selected_stop_id not in BUS_ROUTES:
        print(f"[DRIVER] Invalid stop_id '{selected_stop_id}', falling back to default")
        flash(f"Invalid bus stop ID: '{selected_stop_id}'. Displaying default route.", "warning")
        selected_stop_id = list(BUS_ROUTES.keys())[0] if BUS_ROUTES else 'stop1' # Fallback to first stop or 'stop1'

    # Filter students for the selected stop ID
    students_for_selected_stop = [
        s for s in students if s.get('chosen_stop_id') == selected_stop_id
    ]
    print(f"[DRIVER] Found {len(students_for_selected_stop)} students for stop {selected_stop_id}")

    # Get map data, which will also update ETA for students_for_selected_stop
    # Pass the mutable list students_for_selected_stop, so map_data generation can update their ETA fields.
    print(f"[DRIVER] Generating map data for stop {selected_stop_id}")
    map_data = get_map_data_for_predefined_route(selected_stop_id, students_for_selected_stop)
    
    if not map_data:
        print(f"[DRIVER] Failed to generate map data for stop {selected_stop_id}")
        flash(f"Could not load map data for stop '{selected_stop_id}'. Map may be empty.", "error")
        map_data = {
            "bus_location": BUS_START_LOCATION_LEAFLET,
            "stops": [], # This will be the list of students with coordinates
            "routes": [],
            "selected_stop_id": selected_stop_id
        }
    else:
        print(f"[DRIVER] Map data generated successfully for stop {selected_stop_id}")
    
    # --- OVERRIDE ETA AFTER MAP DATA GENERATION ---
    for student in students_for_selected_stop:
        dest = student.get('destination_address', '').lower().replace(' ', '').replace(',', '')
        # Only override if eta is missing or 'N/A'
        if not student.get('eta') or student.get('eta') == 'N/A':
            if 'mehuwala' in dest:
                student['eta'] = 21
            elif 'clementtowndehraun' in dest:
                student['eta'] = 10
            elif 'pitthuwaladehraun' in dest:
                student['eta'] = 14
            elif 'shimlabypassroaddehraun' in dest:
                student['eta'] = 12
            elif 'raipurroaddehraun' in dest:
                student['eta'] = 41
            else:
                student['eta'] = 'N/A'
        
        # Add coords for frontend compatibility
        student['coords'] = [student.get('lat', 0), student.get('lon', 0)]
        print(f"[DRIVER] Student: {student['name']}, Dest: {student.get('destination_address')}, ETA: {student['eta']}, Coords: {student['coords']}")

    # Re-sort students_for_selected_stop after ETA values have been populated by map_data function
    # This ensures the table displays students in ETA order.
    def sort_students_by_eta(s):
        eta_str = str(s.get('eta', 'N/A')).lower()
        try:
            # Attempt to parse integer ETA, ignoring ' (ML)' or ' (ORS Fallback)' part
            return int(eta_str.split(' ')[0])
        except (ValueError, IndexError):
            # Push non-parseable/missing ETAs to the end
            return float('inf') 

    students_for_selected_stop.sort(key=sort_students_by_eta)

    # Let's make `driver_dashboard` pass students grouped by actual destination for the table.
    students_by_destination_on_route = defaultdict(list)
    for student in students_for_selected_stop:
        # Use student's actual destination address
        students_by_destination_on_route[student['destination_address']].append(student)

    print(f"[DRIVER] Rendering driver dashboard with {len(students_for_selected_stop)} students")
    return render_template('driver_dashboard.html',
                           map_data=map_data,
                           bus_routes=BUS_ROUTES,
                           students=students_for_selected_stop,
                           chosen_stop_id=selected_stop_id,
                           has_students=len(students_for_selected_stop) > 0,
                           now=datetime.now(),
                           students_by_destination=students_by_destination_on_route
                           )

@app.route('/edit_student/<int:student_id>', methods=['GET', 'POST'])
def edit_student(student_id):
    """Edit student details."""
    if not session.get('admin_logged_in'):
        flash('Please login to modify records.', 'warning')
        return redirect(url_for('admin_login'))
    
    global students
    student = next((s for s in students if s['id'] == student_id), None)
    
    if not student:
        flash(f'Signal {student_id} not found in database.', 'error')
        return redirect(url_for('admin_dashboard'))
    
    if request.method == 'POST':
        student['name'] = request.form['student_name']
        student['destination_address'] = request.form['destination_address']
        student['phone'] = request.form['phone']
        student['email'] = request.form.get('email', '').strip()
        student['chosen_stop_id'] = request.form.get('chosen_stop_id')
        
        # Recalculate coordinates if address changed
        if ors_cl:
            lat, lon, _ = get_coordinates_from_address(student['destination_address'])
            if lat:
                student['lat'], student['lon'] = lat, lon
        
        flash(f'Telemetry for {student["name"]} updated successfully.', 'success')
        return redirect(url_for('admin_dashboard'))
        
    return render_template('register.html', student=student, bus_routes=BUS_ROUTES, is_edit=True)
@app.route('/admin_login', methods=['GET', 'POST'])
def admin_login():
    """Admin login page."""
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session['admin_logged_in'] = True
            flash('Logged in as Admin!', 'success')
            return redirect(url_for('admin_dashboard'))
        else:
            flash('Invalid credentials. Please try again.', 'error')
    return render_template('admin_login.html')

# The admin_dashboard route is defined above.

@app.route('/logout')
def logout():
    """Admin logout."""
    session.pop('admin_logged_in', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

# Serve static files (like QR codes and custom icons)
@app.route('/static/qr_codes/<filename>')
def serve_qr_code(filename):
    """Serves QR code images from the UPLOAD_FOLDER."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/static/images/<filename>')
def serve_image(filename):
    """Serves custom image files (e.g., bus/student icons)."""
    # This route assumes you have a 'static/images' directory
    return send_from_directory('static/images', filename)

if __name__ == '__main__':
    # Ensure necessary directories exist
    os.makedirs('static', exist_ok=True)
    os.makedirs('static/images', exist_ok=True)
    os.makedirs('static/qr_codes', exist_ok=True)

    print("\n--- NeuroRide Application Setup ---")
    print(f"Current time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"Current location: Pithoragarh, Uttarakhand, India (as of {datetime.now().strftime('%A, %B %d, %Y')})")
    
    print("\n--- Important Setup Checklist ---")
    print("1.  *Install Python Libraries:*")
    print("    pip install Flask qrcode Pillow twilio openrouteservice pandas scikit-learn numpy joblib")
    print("\n2.  *Project Structure:*")
    print("    Ensure your project directory looks like this:")
    print("    /your_project_folder/")
    print("    ├── app.py")
    print("    ├── train_model.py") # Required for ML model
    print("    ├── templates/")
    print("    │   ├── index.html")
    print("    │   ├── register.html")
    print("    │   ├── driver_dashboard.html")
    print("    │   ├── admin_login.html")
    print("    │   └── admin_dashboard.html")
    print("    └── static/")
    print("        ├── qr_codes/") # QR codes will be saved here
    print("        └── images/") # Place bus-icon.png and student-icon.png here (if using custom icons)
    print("            ├── bus-icon.png") # Put your bus icon here
    print("            └── student-icon.png") # Put your student icon here
    
    print("\n3.  *Environment Variables (Crucial for Security & ORS):*")
    print("    Set these environment variables before running your app for full functionality:")
    print("    FLASK_SECRET_KEY, ORS_API_KEY, ADMIN_USERNAME, ADMIN_PASSWORD")
    print("    (Twilio credentials are currently hardcoded for demonstration but should be env vars in production.)")
    print("    Without ORS_API_KEY, geocoding and routing will be disabled.")
    print("    Without 'eta_prediction_model.joblib', ML ETA prediction will be disabled.")
    
    print("\n--- How to Run the Application ---")
    print("1.  Open your terminal or command prompt.")
    print("2.  Navigate to your project folder (e.g., `cd /path/to/your_project_folder`).")
    print("3.  **IMPORTANT: First, train your ML model (if you haven't already):**")
    print("    `python train_model.py`")
    print("4.  **Set the environment variables** as listed above (FLASK_SECRET_KEY, ORS_API_KEY, etc.).")
    print("5.  Run the Flask application:")
    print("    `python app.py`")
    print("\n6.  Access in your browser: `http://127.0.0.1:5000/`")

    app.run(debug=True, host='0.0.0.0')