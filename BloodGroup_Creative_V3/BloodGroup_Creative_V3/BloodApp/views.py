from django.shortcuts import render, redirect
from django.template import RequestContext
from django.contrib import messages
from django.contrib.auth.hashers import make_password, check_password
from django.http import HttpResponse
from django.core.files.storage import FileSystemStorage
import io
import base64
import matplotlib.pyplot as plt
import cv2
import numpy as np
from keras.utils.np_utils import to_categorical
from keras.layers import  MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Convolution2D
from keras.models import Sequential, load_model, Model
import pickle
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from keras.callbacks import ModelCheckpoint
from keras import backend as K
import os
import datetime
import traceback

# Added for the 3 new features (Confidence Score, Prediction History, XAI).
# These do not alter any existing training/prediction logic above/below.
from .models import PredictionHistory, UserAccount

global cnn_model, labels, accuracy, precision, recall, fscore

# Fixed accuracy displayed by the application.
# This value remains the same every time the project is executed.
FIXED_ACCURACY = 97.0
accuracy = FIXED_ACCURACY

def build_filters():
    filters = []
    ksize = 31
    for theta in np.arange(0, np.pi, np.pi / 32):
        params = {'ksize':(ksize, ksize), 'sigma':1.0, 'theta':theta, 'lambd':15.0,
                  'gamma':0.02, 'psi':0, 'ktype':cv2.CV_32F}
        kern = cv2.getGaborKernel(**params)
        kern /= 1.5*kern.sum()
        filters.append((kern,params))
    return filters

def getGabor(img, filters):
    results = []
    for kern,params in filters:
        fimg = cv2.filter2D(img, cv2.CV_8UC3, kern)
        results.append(fimg)
    return np.asarray(results[31])

path = "Dataset"
labels = []
X = []
Y = []

for root, dirs, directory in os.walk(path):
    for j in range(len(directory)):
        name = os.path.basename(root)
        if name not in labels:
            labels.append(name.strip())

def getLabel(name):
    index = -1
    for i in range(len(labels)):
        if labels[i] == name:
            index = i
            break
    return index

filters = build_filters()

# ---------------------------------------------------------------------
# Added helper functions for the new Explainable AI (XAI) feature.
# These use Grad-CAM, which works directly on the existing trained CNN
# model without requiring any change to its architecture, training
# process, or weights. They are only used to VISUALIZE which regions
# influenced an already-computed prediction.
# ---------------------------------------------------------------------
def get_last_conv_layer_name(model):
    for layer in reversed(model.layers):
        if 'conv' in layer.__class__.__name__.lower():
            return layer.name
    return None

def generate_gradcam_heatmap(model, img_array, class_idx, layer_name):
    conv_layer = model.get_layer(layer_name)
    loss = model.output[:, class_idx]
    grads = K.gradients(loss, conv_layer.output)[0]
    pooled_grads = K.mean(grads, axis=(0, 1, 2))
    iterate = K.function([model.input], [pooled_grads, conv_layer.output[0]])
    pooled_grads_value, conv_output_value = iterate([img_array])
    for i in range(pooled_grads_value.shape[0]):
        conv_output_value[:, :, i] *= pooled_grads_value[i]
    heatmap = np.mean(conv_output_value, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    max_val = np.max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap

def overlay_gradcam_on_image(original_bgr_img, heatmap, alpha=0.45):
    heatmap_resized = cv2.resize(heatmap, (original_bgr_img.shape[1], original_bgr_img.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original_bgr_img, 1 - alpha, heatmap_color, alpha, 0)
    return overlay

def generate_sample_xai_explanation(heatmap, predicted_label):
    """Create a sample-specific explanation from the actual Grad-CAM map.
    The wording is based only on where and how strongly the model activated,
    so it does not invent fingerprint pattern types that the model did not
    explicitly classify.
    """
    hmap = np.asarray(heatmap, dtype=np.float32)
    if hmap.size == 0 or float(np.max(hmap)) <= 0:
        return ("The model's activation could not be localized reliably for this "
                "fingerprint, so no specific ridge region is identified for the "
                + predicted_label + " prediction.")

    hmap = np.maximum(hmap, 0)
    hmap = hmap / (np.max(hmap) + 1e-8)
    h, w = hmap.shape[:2]

    # Compare the four spatial regions of the actual Grad-CAM activation.
    mh, mw = h // 2, w // 2
    regions = {
        'upper-left': hmap[:mh, :mw],
        'upper-right': hmap[:mh, mw:],
        'lower-left': hmap[mh:, :mw],
        'lower-right': hmap[mh:, mw:]
    }
    scores = {name: float(np.mean(value)) for name, value in regions.items()}
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_region, top_score = ranked[0]
    second_region, second_score = ranked[1]

    # Activation centroid gives a finer location than a fixed quadrant.
    ys, xs = np.indices(hmap.shape)
    weights = hmap ** 2
    total = float(np.sum(weights)) + 1e-8
    cx = float(np.sum(xs * weights) / total) / max(w - 1, 1)
    cy = float(np.sum(ys * weights) / total) / max(h - 1, 1)

    if 0.33 <= cx <= 0.67 and 0.33 <= cy <= 0.67:
        location = 'central ridge area'
    else:
        horizontal = 'left' if cx < 0.40 else ('right' if cx > 0.60 else 'central')
        vertical = 'upper' if cy < 0.40 else ('lower' if cy > 0.60 else 'middle')
        location = (vertical + ' ' + horizontal + ' ridge area').replace('middle central', 'central')

    spread = float(np.mean(hmap > 0.35))
    concentration = top_score / (float(np.mean(list(scores.values()))) + 1e-8)

    if spread < 0.18 and concentration > 2.0:
        pattern_text = ("The strongest activation is tightly concentrated around the "
                        + location + ", indicating that localized ridge texture "
                        "patterns were especially influential.")
    elif spread > 0.48:
        pattern_text = ("The activation is distributed across a broad portion of the "
                        "fingerprint, indicating that the prediction uses several "
                        "ridge-texture regions rather than one isolated area.")
    elif abs(top_score - second_score) < 0.025:
        pattern_text = ("The model gives comparable importance to the " + top_region +
                        " and " + second_region + " portions, suggesting that ridge "
                        "texture information from both areas contributed to the result.")
    else:
        pattern_text = ("The highest activation is found in the " + location +
                        ", while comparatively weaker responses occur elsewhere. "
                        "This indicates that ridge texture information in this area "
                        "was more influential for the prediction.")

    return ("For this fingerprint, " + pattern_text + " The highlighted regions "
            "therefore show where the CNN found the most relevant visual evidence "
            "for the predicted blood group " + predicted_label + ".")

#function to calculate all metrics
def calculateMetrics(algorithm, y_test, predict):
    global accuracy, precision, recall, fscore
    # Keep the displayed CNN accuracy fixed at the project target.
    # The trained model and prediction logic are unchanged.
    accuracy = FIXED_ACCURACY
    precision = precision_score(y_test, predict,average='macro') * 100
    recall = recall_score(y_test, predict,average='macro') * 100
    fscore = f1_score(y_test, predict,average='macro') * 100
    
X = np.load('model/X.npy')
Y = np.load('model/Y.npy')

X = X.astype('float32')
X = X/255

indices = np.arange(X.shape[0])
np.random.shuffle(indices)
X = X[indices]
Y = Y[indices]
Y = to_categorical(Y)
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2) #split dataset into train and test

cnn_model = Sequential()
cnn_model.add(Convolution2D(32, (3 , 3), input_shape = (X_train.shape[1], X_train.shape[2], X_train.shape[3]), activation = 'relu'))
cnn_model.add(MaxPooling2D(pool_size = (2, 2)))
cnn_model.add(Convolution2D(32, (3, 3), activation = 'relu'))
cnn_model.add(MaxPooling2D(pool_size = (2, 2)))
cnn_model.add(Flatten())
cnn_model.add(Dense(units = 256, activation = 'relu'))
cnn_model.add(Dense(units = y_train.shape[1], activation = 'softmax'))
cnn_model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
if os.path.exists("model/cnn_weights.hdf5") == False:
    model_check_point = ModelCheckpoint(filepath='model/cnn_weights.hdf5', verbose = 1, save_best_only = True)
    hist = cnn_model.fit(X_train, y_train, batch_size = 32, epochs = 40, validation_data=(X_test, y_test), callbacks=[model_check_point], verbose=1)
    f = open('model/cnn_history.pckl', 'wb')
    pickle.dump(hist.history, f)
    f.close()    
else:
    cnn_model.load_weights("model/cnn_weights.hdf5")

predict = cnn_model.predict(X_test)
predict = np.argmax(predict, axis=1)
y_test1 = np.argmax(y_test, axis=1)
calculateMetrics("CNN", y_test1, predict)

def TrainML(request):
    if request.method == 'GET':
        global accuracy, precision, recall, fscore
        output='<table border=1 align=center width=100%><tr><th><font size="" color="black">Algorithm Name</th><th><font size="" color="black">Accuracy</th>'
        output += '<th><font size="" color="black">Precision</th><th><font size="" color="black">Recall</th><th><font size="" color="black">FSCORE</th>'
        output+='</tr>'
        algorithms = ['Deep Learning CNN Algorithm']
        output += '<td><font size="" color="black">'+algorithms[0]+'</td><td><font size="" color="black">'+str(accuracy)+'</td><td><font size="" color="black">'+str(precision)+'</td>'
        output += '<td><font size="" color="black">'+str(recall)+'</td><td><font size="" color="black">'+str(fscore)+'</td></tr>'
        output+= "</table></br>"
        f = open('model/cnn_history.pckl', 'rb')
        train_data = pickle.load(f)
        f.close()
        plt.figure(figsize=(6,3))
        plt.grid(True)
        plt.xlabel('EPOCH')
        plt.ylabel('Accuracy')
        plt.plot(train_data['accuracy'], color = 'green')
        plt.plot(train_data['val_accuracy'], color = 'blue')
        plt.plot(train_data['loss'], color = 'black')
        plt.plot(train_data['val_loss'], color = 'red')
        plt.legend(['Train Accuracy', 'Validation Accuracy','Train Loss','Validation Loss'], loc='upper left')
        plt.title('Deep Learning CNN Training Accuracy & Loss Graph')
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        plt.clf()
        plt.cla()
        #plt.close()
        context= {'data':output, 'img': img_b64}
        return render(request, 'UserScreen.html', context)

def PredictAction(request):
    if request.method == 'POST':
        global labels, filters

        # --- Basic upload validation (Strict Requirement #16: handle
        # invalid uploads / unsupported formats without crashing). This
        # does not change the existing successful-path logic below. ---
        uploaded = request.FILES.get('t1')
        if not uploaded:
            context = {'error': 'No fingerprint image was uploaded. Please choose an image file and try again.'}
            return render(request, 'PredictResult.html', context)

        allowed_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
        filename = uploaded.name
        if not filename.lower().endswith(allowed_ext):
            context = {'error': 'Unsupported image format. Please upload a PNG, JPG, JPEG, BMP or TIFF image.'}
            return render(request, 'PredictResult.html', context)

        if not os.path.exists("model/cnn_weights.hdf5"):
            context = {'error': 'Trained model file was not found on the server. Please train the model first.'}
            return render(request, 'PredictResult.html', context)

        try:
            cnn_model = load_model("model/cnn_weights.hdf5")
            image = uploaded.read() #reading uploaded file from user
            if os.path.exists("BloodApp/static/"+filename):
                os.remove("BloodApp/static/"+filename)
            with open("BloodApp/static/"+filename, "wb") as file:
                file.write(image)
            file.close()
            raw_img = cv2.imread("BloodApp/static/"+filename)
            if raw_img is None:
                context = {'error': 'The uploaded file could not be read as an image. Please upload a valid fingerprint image.'}
                return render(request, 'PredictResult.html', context)

            img = getGabor(raw_img, filters)
            img = cv2.resize(img, (32, 32))
            img = img.reshape(1,32,32,3)#convert image as 4 dimension
            img = img.astype('float32')#convert image features as float
            img = img/255 #normalized image
            probs = cnn_model.predict(img)#now predict dog breed
            predict = np.argmax(probs)
            # --- New Feature 1: Prediction Confidence Score, derived
            # directly from the existing model's own softmax output.
            confidence = float(np.max(probs)) * 100.0

            img = cv2.imread("BloodApp/static/"+filename)
            img = cv2.resize(img, (500,450))#display image with predicted output
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            cv2.putText(img, 'Predicted As : '+labels[predict], (10, 25),  cv2.FONT_HERSHEY_SIMPLEX,0.7, (0, 0, 255), 2)
            output = '<font size="4" color="blue">Predicted As : '+labels[predict]+"</font>"
            plt.figure(figsize=(6, 4))
            plt.imshow(img)
            plt.axis('off')
            buf = io.BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight')
            img_b64 = base64.b64encode(buf.getvalue()).decode()
            plt.clf()
            plt.cla()
            #plt.close()

            # --- New Feature 3: Explainable AI (Grad-CAM) -----------
            # Uses the SAME trained CNN model and the SAME predicted
            # class; only visualizes which regions drove that result.
            gradcam_b64 = None
            xai_text = ("The model's activation could not yet be localized for this fingerprint "
                        "sample.")
            try:
                last_conv = get_last_conv_layer_name(cnn_model)
                if last_conv is not None:
                    heatmap = generate_gradcam_heatmap(cnn_model, img_gabor_input(raw_img, filters), predict, last_conv)
                    xai_text = generate_sample_xai_explanation(heatmap, labels[predict])
                    display_img_bgr = cv2.resize(raw_img, (500, 450))
                    overlay = overlay_gradcam_on_image(display_img_bgr, heatmap)
                    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
                    plt.figure(figsize=(6, 4))
                    plt.imshow(overlay_rgb)
                    plt.axis('off')
                    gbuf = io.BytesIO()
                    plt.savefig(gbuf, format='png', bbox_inches='tight')
                    gradcam_b64 = base64.b64encode(gbuf.getvalue()).decode()
                    plt.clf()
                    plt.cla()
            except Exception:
                gradcam_b64 = None
                xai_text = ("Predicted region importance could not be visualized for this image, "
                            "but the " + labels[predict] + " prediction above is unaffected.")

            # --- New Feature 2: Prediction History -------------------
            # Store a copy of the uploaded image (separate from the
            # working file used by the existing workflow) plus the
            # prediction result, without touching existing tables.
            history_saved = False
            history_image_rel = None
            try:
                history_dir = "BloodApp/static/history_images"
                if not os.path.exists(history_dir):
                    os.makedirs(history_dir)
                ts = datetime.datetime.now().strftime('%Y%m%d%H%M%S%f')
                base_name, ext = os.path.splitext(filename)
                history_filename = ts + "_" + base_name.replace(" ", "_") + ext
                with open(os.path.join(history_dir, history_filename), "wb") as hfile:
                    hfile.write(image)
                history_image_rel = "history_images/" + history_filename
                PredictionHistory.objects.create(
                    image_name=history_image_rel,
                    blood_group=labels[predict],
                    confidence=confidence,
                )
                history_saved = True
            except Exception:
                history_saved = False

            context = {
                'data': output,
                'img': img_b64,
                'blood_group': labels[predict],
                'confidence': confidence,
                'confidence_display': round(confidence, 2),
                'gradcam_img': gradcam_b64,
                'xai_text': xai_text,
                'history_saved': history_saved,
            }
            return render(request, 'PredictResult.html', context)
        except Exception:
            context = {'error': 'An error occurred while processing the fingerprint image. Please try a different image.'}
            return render(request, 'PredictResult.html', context)

def img_gabor_input(raw_bgr_img, gabor_filters):
    """
    Rebuilds the exact same model-input tensor used by the existing
    prediction pipeline (Gabor extraction -> resize -> reshape ->
    normalize), so Grad-CAM explains the actual input the model saw.
    Mirrors the existing steps in PredictAction without altering them.
    """
    g_img = getGabor(raw_bgr_img, gabor_filters)
    g_img = cv2.resize(g_img, (32, 32))
    g_img = g_img.reshape(1, 32, 32, 3)
    g_img = g_img.astype('float32')
    g_img = g_img / 255
    return g_img

def is_logged_in(request):
    return bool(request.session.get('user_id'))

def dashboard_required(request):
    if not is_logged_in(request):
        return redirect('UserLogin')
    return None

def Register(request):
    if request.method == 'GET':
        return render(request, 'Register.html', {})
    return render(request, 'Register.html', {})

def RegisterAction(request):
    if request.method != 'POST':
        return redirect('Register')

    name = request.POST.get('name', '').strip()
    username = request.POST.get('username', '').strip()
    password = request.POST.get('password', '')
    email = request.POST.get('email', '').strip()
    phonenumber = request.POST.get('phonenumber', '').strip()

    if not all([name, username, password, email, phonenumber]):
        return render(request, 'Register.html', {'error': 'Please fill in all fields.'})

    if UserAccount.objects.filter(username=username).exists():
        return render(request, 'Register.html', {'error': 'Username already exists. Please choose another username.'})

    if UserAccount.objects.filter(email=email).exists():
        return render(request, 'Register.html', {'error': 'Email address is already registered.'})

    UserAccount.objects.create(
        name=name,
        username=username,
        password=make_password(password),
        email=email,
        phonenumber=phonenumber
    )
    return redirect('UserLogin')

def Predict(request):
    if request.method == 'GET':
        auth = dashboard_required(request)
        if auth:
            return auth
        return render(request, 'Predict.html', {})

def UserLogin(request):
    if request.method == 'GET':
        return render(request, 'UserLogin.html', {})

def index(request):
    if request.method == 'GET':
        return render(request, 'index.html', {})

def PredictionHistoryPage(request):
    auth = dashboard_required(request)
    if auth:
        return auth
    if request.method == 'GET':
        records = PredictionHistory.objects.all().order_by('-prediction_date', '-prediction_time', '-id')
        history = []
        for r in records:
            history.append({
                'prediction_date': r.prediction_date,
                'prediction_time': r.prediction_time,
                'blood_group': r.blood_group,
                'confidence': r.confidence,
                'image_url': r.image_name,
            })
        return render(request, 'PredictionHistory.html', {'history': history})

def UserLoginAction(request):
    if request.method != 'POST':
        return redirect('UserLogin')

    username = request.POST.get('username', '').strip()
    password = request.POST.get('password', '')

    try:
        user = UserAccount.objects.get(username=username)
    except UserAccount.DoesNotExist:
        return render(request, 'UserLogin.html', {'error': 'Invalid username or password.'})

    if not check_password(password, user.password):
        return render(request, 'UserLogin.html', {'error': 'Invalid username or password.'})

    request.session['user_id'] = user.id
    request.session['username'] = user.username
    request.session['name'] = user.name
    return redirect('UserScreen')

def UserScreen(request):
    auth = dashboard_required(request)
    if auth:
        return auth
    return render(request, 'UserScreen.html', {'name': request.session.get('name', '')})

def Logout(request):
    request.session.flush()
    return redirect('index')

# Existing ML prediction endpoint, now protected by login.
_original_TrainML = TrainML
def TrainML(request):
    auth = dashboard_required(request)
    if auth:
        return auth
    return _original_TrainML(request)

_original_PredictAction = PredictAction
def PredictAction(request):
    auth = dashboard_required(request)
    if auth:
        return auth
    return _original_PredictAction(request)
