from __future__ import annotations
import tensorflow as tf
from tensorflow import keras
L=keras.layers

def inverted(x,expand,out_channels,stride,name):
 in_channels=int(x.shape[-1]);shortcut=x
 if expand!=1:
  x=L.Conv1D(in_channels*expand,1,use_bias=False,name=name+"_expand")(x);x=L.BatchNormalization(name=name+"_expand_bn")(x);x=L.ReLU(max_value=6)(x)
 x=L.DepthwiseConv1D(3,strides=stride,padding="same",use_bias=False,name=name+"_depthwise")(x);x=L.BatchNormalization(name=name+"_dw_bn")(x);x=L.ReLU(max_value=6)(x)
 x=L.Conv1D(out_channels,1,use_bias=False,name=name+"_project")(x);x=L.BatchNormalization(name=name+"_project_bn")(x)
 return L.Add()([shortcut,x]) if stride==1 and in_channels==out_channels else x


def build_mobilenetv2(input_shape=(None,1),num_classes=3,dropout=.2,alpha=1.):
 def channels(n):
  target=n*alpha; rounded=max(8,int(target+4)//8*8)
  return rounded+8 if rounded<.9*target else rounded
 inp=keras.Input(input_shape);x=L.Conv1D(channels(32),3,strides=2,padding="same",use_bias=False)(inp);x=L.BatchNormalization()(x);x=L.ReLU(max_value=6)(x)
 settings=((1,16,1,1),(6,24,2,2),(6,32,3,2),(6,64,4,2),(6,96,3,1),(6,160,3,2),(6,320,1,1));k=0
 for t,c,n,s in settings:
  for i in range(n):k+=1;x=inverted(x,t,channels(c),s if i==0 else 1,f"ir{k}")
 x=L.Conv1D(1280,1,use_bias=False)(x);x=L.BatchNormalization()(x);x=L.ReLU(max_value=6)(x);x=L.GlobalAveragePooling1D()(x);x=L.Dropout(dropout)(x);out=L.Dense(num_classes,activation="softmax",name="probabilities")(x)
 return keras.Model(inp,out,name="MobileNetV2_1D")
