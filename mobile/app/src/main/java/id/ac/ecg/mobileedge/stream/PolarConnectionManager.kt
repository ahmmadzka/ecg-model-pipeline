package id.ac.ecg.mobileedge.stream

import android.content.Context
import com.polar.sdk.api.*
import com.polar.sdk.api.PolarBleApi.PolarBleSdkFeature.*
import com.polar.sdk.api.PolarBleApi.PolarDeviceDataType
import com.polar.sdk.api.model.*
import com.polar.androidcommunications.api.ble.model.DisInfo
import kotlinx.coroutines.*
import java.util.UUID

class PolarConnectionManager(context:Context,private val scope:CoroutineScope,
    private val event:(String,String)->Unit,private val samples:(List<EcgPoint>)->Unit,
    private val found:(PolarDeviceInfo)->Unit,private val failure:(Throwable)->Unit) {
    // Do not touch the Bluetooth adapter before runtime permission is granted.
    private val apiDelegate=lazy { createApi(context) }
    private val api get()=apiDelegate.value
    var deviceId:String?=null; private set
    var connected=false; private set
    var ready=false; private set
    var sensorBattery:Int?=null; private set
    var heartRate:Int?=null; private set
    private var readiness:Job?=null
    private var scan:Job?=null; private var streaming:Job?=null
    private fun createApi(context:Context):PolarBleApi {
        val api=PolarBleApiDefaultImpl.defaultImplementation(context,setOf(FEATURE_POLAR_ONLINE_STREAMING,FEATURE_BATTERY_INFO,FEATURE_DEVICE_INFO,FEATURE_HR))
        api.setAutomaticReconnection(false)
        api.setApiCallback(object:PolarBleApiCallback(){
            override fun hrNotificationReceived(identifier:String,data:PolarHrData.PolarHrSample){heartRate=data.hr.takeIf{it>0};event("heart_rate",heartRate?.toString() ?: "unavailable")}
            override fun deviceConnecting(info:PolarDeviceInfo){event("connecting",info.deviceId)}
            override fun deviceConnected(info:PolarDeviceInfo){deviceId=info.deviceId; connected=true;ready=false; event("connected",info.toString())}
            override fun deviceDisconnected(info:PolarDeviceInfo){disconnected(info,"legacy_callback")}
            override fun deviceDisconnected(info:PolarDeviceInfo,reason:PolarBleDisconnectInfo){disconnected(info,reason.toString())}
            override fun blePowerStateChanged(powered:Boolean){if(!powered){connected=false;ready=false;event("disconnected","Bluetooth mati")};event("bluetooth_power",powered.toString())}
            override fun bleSdkFeatureReady(identifier:String,feature:PolarBleApi.PolarBleSdkFeature){
                if(feature==FEATURE_POLAR_ONLINE_STREAMING)verifyEcgReady(identifier)
            }
            override fun bleSdkFeaturesReadiness(identifier:String,readyFeatures:List<PolarBleApi.PolarBleSdkFeature>,unavailableFeatures:List<PolarBleApi.PolarBleSdkFeature>){
                if(FEATURE_POLAR_ONLINE_STREAMING in readyFeatures)verifyEcgReady(identifier)
                else if(FEATURE_POLAR_ONLINE_STREAMING in unavailableFeatures){ready=false;event("ecg_unavailable","ECG tidak tersedia pada sensor") }
            }
            override fun batteryLevelReceived(identifier:String,level:Int){sensorBattery=level; event("sensor_battery",level.toString())}
            override fun disInformationReceived(identifier:String,uuid:UUID,value:String){event("sensor_device_info","$uuid=$value")}
            override fun disInformationReceived(identifier:String,disInfo:DisInfo){event("sensor_device_info",disInfo.toString())}
            override fun htsNotificationReceived(identifier:String,data:PolarHealthThermometerData){event("sensor_thermometer",data.toString())}
        })
        return api
    }
    private fun verifyEcgReady(identifier:String){
        if(ready||readiness?.isActive==true||streaming!=null)return
        readiness=scope.launch{
            try{
                val settings=withTimeoutOrNull(10000){api.requestStreamSettings(identifier,PolarDeviceDataType.ECG)}?:throw IllegalStateException("Pemeriksaan ECG timeout; coba Periksa sensor")
                require(settings.settings[PolarSensorSetting.SettingType.SAMPLE_RATE]?.contains(130)==true){"ECG 130 Hz tidak tersedia"}
                if(connected&&deviceId==identifier){ready=true;event("ecg_ready",identifier)}
            }catch(e:CancellationException){throw e}catch(e:Exception){ready=false;event("ecg_unavailable",e.message?:"Sensor belum siap")}
        }
    }
    private fun disconnected(info:PolarDeviceInfo,reason:String){
        if(info.deviceId!=deviceId||(!connected&&!ready))return
        connected=false;ready=false;sensorBattery=null;heartRate=null;readiness?.cancel();streaming?.cancel();streaming=null
        event("disconnected","$info $reason")
    }
    fun search(){
        scan?.cancel(); scan=scope.launch {
            try { event("scanning","15 detik");withTimeoutOrNull(15000){api.searchForDevice().collect{if(it.name.contains("H10",true)) found(it)}};event("scan_completed","Pilih sensor atau scan ulang; periksa strap dan Bluetooth jika daftar kosong.") }
            catch(e:CancellationException){throw e}catch(e:Exception){failure(e)}
        }
    }
    fun checkReadiness(){deviceId?.let{verifyEcgReady(it)}}
    fun connect(id:String){
        scan?.cancel()
        if(connected&&deviceId==id){event(if(ready)"ecg_ready" else "connected",id);return}
        readiness?.cancel();if(connected)deviceId?.let{api.disconnectFromDevice(it)}
        connected=false;sensorBattery=null;heartRate=null;ready=false;event("connecting",id);api.connectToDevice(id)
    }
    fun stream(){
        check(connected&&ready){"H10 belum siap ECG"}; check(streaming==null){"Stream sudah aktif"}
        val id=deviceId!!
        streaming=scope.launch {
            try{
                val settings=api.requestStreamSettings(id,PolarDeviceDataType.ECG)
                val sampleRate=PolarSensorSetting.SettingType.SAMPLE_RATE
                require(settings.settings[sampleRate]?.contains(130)==true){"Sensor tidak menawarkan ECG 130 Hz"}
                val selected=settings.settings.mapValues{(key,values)->if(key==sampleRate)130 else values.max()}
                val config=PolarSensorSetting(selected)
                event("stream_settings",selected.toString())
                api.startEcgStreaming(id,config).collect{frame->
                    val points=frame.samples.map{sample->
                        require(sample is EcgSample){"Format ECG sensor bukan EcgSample H10"}
                        EcgPoint(sample.timeStamp,sample.voltage.toDouble())
                    }
                    samples(points)
                }
                event("stream_ended","completed_by_sdk")
            }catch(e:CancellationException){throw e}catch(e:Exception){failure(e)}
        }
    }
    fun stopScan(){scan?.cancel();scan=null}
    fun stopStream(){streaming?.cancel(); streaming=null}
    fun disconnect(){readiness?.cancel();stopStream(); deviceId?.let{api.disconnectFromDevice(it)}; connected=false;ready=false;sensorBattery=null;heartRate=null;event("disconnected","Diputuskan pengguna")}
    fun close(){readiness?.cancel();scan?.cancel();stopStream();if(apiDelegate.isInitialized())api.shutDown()}
    companion object { fun version()=PolarBleApiDefaultImpl.versionInfo() }
}
