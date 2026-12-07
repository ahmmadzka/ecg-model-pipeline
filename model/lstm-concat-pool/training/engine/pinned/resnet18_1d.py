from __future__ import annotations
import tensorflow as tf
from tensorflow import keras
L=keras.layers

def res_block(x,filters,stride,name):
 shortcut=x
 x=L.Conv1D(filters,3,strides=stride,padding="same",use_bias=False,name=name+"_conv1")(x);x=L.BatchNormalization(name=name+"_bn1")(x);x=L.ReLU(name=name+"_relu1")(x)
 x=L.Conv1D(filters,3,padding="same",use_bias=False,name=name+"_conv2")(x);x=L.BatchNormalization(name=name+"_bn2")(x)
 if stride!=1 or int(shortcut.shape[-1])!=filters:
  shortcut=L.Conv1D(filters,1,strides=stride,use_bias=False,name=name+"_proj")(shortcut);shortcut=L.BatchNormalization(name=name+"_proj_bn")(shortcut)
 return L.ReLU(name=name+"_out")(L.Add()([x,shortcut]))


def build_resnet18(input_shape=(None,1),num_classes=3,dropout=.2,stem_conv_stride=2,stem_pool_stride=2):
 inp=keras.Input(input_shape);x=L.Conv1D(64,7,strides=stem_conv_stride,padding="same",use_bias=False,name="stem_conv")(inp);x=L.BatchNormalization(name="stem_bn")(x);x=L.ReLU()(x);x=L.MaxPool1D(3,strides=stem_pool_stride,padding="same")(x)
 for stage,(filters,blocks) in enumerate(zip((64,128,256,512),(2,2,2,2))):
  for block in range(blocks):x=res_block(x,filters,2 if stage>0 and block==0 else 1,f"s{stage+1}_b{block+1}")
 x=L.GlobalAveragePooling1D()(x);x=L.Dropout(dropout)(x);out=L.Dense(num_classes,activation="softmax",name="probabilities")(x)
 return keras.Model(inp,out,name="ResNet18_1D")
