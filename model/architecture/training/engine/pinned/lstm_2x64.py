from __future__ import annotations
import tensorflow as tf
from tensorflow import keras
L=keras.layers

def build_lstm(input_shape=(None,1),num_classes=3,dropout=.2):
 inp=keras.Input(input_shape);x=L.LSTM(64,return_sequences=True,dropout=dropout,recurrent_dropout=0,name="lstm1")(inp);x=L.LSTM(64,dropout=dropout,recurrent_dropout=0,name="lstm2")(x);x=L.Dropout(dropout)(x);out=L.Dense(num_classes,activation="softmax",name="probabilities")(x)
 return keras.Model(inp,out,name="LSTM_2x64")
