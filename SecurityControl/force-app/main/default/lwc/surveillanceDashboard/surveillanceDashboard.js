
import { LightningElement, api, track, wire } from 'lwc';
import getLatestAlerts from '@salesforce/apex/SecurityDashboardController.getLatestAlerts';
import assignAndAcknowledge from '@salesforce/apex/SecurityDashboardController.assignAndAcknowledge';
import getPatrolUsers from '@salesforce/apex/SecurityDashboardController.getPatrolUsers';
import { ShowToastEvent } from 'lightning/platformShowToastEvent';
import { CurrentPageReference } from 'lightning/navigation';

export default class SurveillanceDashboard extends LightningElement {

    // 🔥 FLAGS
    @track isPatrolApp = false;
    @api appVariant;

    // 🔥 MODAL
    @track showModal = false;
    @track patrolOptions = [];
    selectedAlertId;
    selectedPatrolId;
    selectedCameraId;

    // 🔥 ALERT TRACKING
    alertTracker = {};

    // 🔥 CAMERA DATA
 @track cameras = [
    { 
        id: 'cam1', 
        location: 'Rockfort Temple Entrance', 
        lat: 10.8271, 
        lng: 78.6970, 
        statusText: 'Normal', 
        hasThreat: false, 
        iconName: 'utility:check', 
        iconVariant: 'success', 
        listClass: 'location-item state-safe',
        cardClass: 'cam-card',
        statusClass: 'status-label status-safe'
    },
    { 
        id: 'cam2', 
        location: 'Central Bus Stand', 
        lat: 10.7933, 
        lng: 78.6811, 
        statusText: 'Normal', 
        hasThreat: false, 
        iconName: 'utility:check', 
        iconVariant: 'success', 
        listClass: 'location-item state-safe',
        cardClass: 'cam-card',
        statusClass: 'status-label status-safe'
    },
    { 
        id: 'cam3', 
        location: 'Chathiram Bus Stand', 
        lat: 10.8296, 
        lng: 78.6917, 
        statusText: 'Normal', 
        hasThreat: false, 
        iconName: 'utility:check', 
        iconVariant: 'success', 
        listClass: 'location-item state-safe',
        cardClass: 'cam-card',
        statusClass: 'status-label status-safe'
    },
    { 
        id: 'cam4', 
        location: 'Srirangam Temple - North Tower', 
        lat: 10.8647, 
        lng: 78.6902, 
        statusText: 'Normal', 
        hasThreat: false, 
        iconName: 'utility:check', 
        iconVariant: 'success', 
        listClass: 'location-item state-safe',
        cardClass: 'cam-card',
        statusClass: 'status-label status-safe'
    },
    { 
        id: 'cam5', 
        location: 'Anna Nagar Main Road', 
        lat: 10.8030, 
        lng: 78.6900, 
        statusText: 'Normal', 
        hasThreat: false, 
        iconName: 'utility:check', 
        iconVariant: 'success', 
        listClass: 'location-item state-safe',
        cardClass: 'cam-card',
        statusClass: 'status-label status-safe'
    }
];
    timer;

    @wire(CurrentPageReference)
    getPageRef(pageRef) {
        let appName = null;

        if (pageRef) {
            // App metadata from the page reference
            appName = pageRef.attributes?.appTarget || pageRef.attributes?.appName || pageRef.attributes?.appId;

            // Sometimes the app context is exposed in state
            if (!appName) {
                appName = pageRef.state?.app || pageRef.state?.c__appName || pageRef.state?.c__appTarget || pageRef.state?.c__appId;
            }
        }

        // Fallback to the browser URL and page title for cases where Lightning page apps do not expose appTarget
        if (!appName && typeof window !== 'undefined') {
            appName = window.location.href || window.location.pathname || document.title;
        }

        console.log('Current Page Reference:', pageRef);
        console.log('Resolved App Name / URL:', appName);

        this.isPatrolApp = !!(appName && appName.toString().toLowerCase().includes('patrol'));
        console.log('isPatrolApp:', this.isPatrolApp);
    }

    get showAcknowledgeButton() {
        if (this.appVariant) {
            return this.appVariant.toString().toLowerCase().includes('patrol');
        }
        return this.isPatrolApp;
    }

    // 🚀 FETCH ALERTS
    fetchAlerts() {
        getLatestAlerts()
            .then(result => {
                this.processAlerts(result);
            })
            .catch(error => {
                console.error('Error fetching alerts', error);
            });
    }

    // 🧠 PROCESS ALERTS
    processAlerts(alerts) {

        let updatedCameras = this.cameras.map(cam => ({
            ...cam,
            statusText: 'Online',
            statusClass: 'status-label status-safe',
            hasThreat: false,
            showButtons: false,
            alertId: null,
            status: null
        }));

        const seenCameras = new Set();

        alerts.forEach(alert => {
            const camId = alert.Camera_ID__c;
            const alertId = alert.Id;
            const currentStatus = alert.Status__c;
            const previousStatus = this.alertTracker[alertId];
            const statusChanged = previousStatus && previousStatus !== currentStatus;

            if (!previousStatus) {
                this.alertTracker[alertId] = currentStatus;

                if (currentStatus === 'Escalated') {
                    this.dispatchEvent(
                        new ShowToastEvent({
                            title: '🚨 Alert Escalated',
                            message: `Camera ${camId} was escalated after no acknowledgement.`,
                            variant: 'error'
                        })
                    );
                } else if (currentStatus !== 'Acknowledged') {
                    this.dispatchEvent(
                        new ShowToastEvent({
                            title: '🚨 New Alert',
                            message: `Camera ${camId} detected threat`,
                            variant: 'warning'
                        })
                    );
                }
            } else if (statusChanged) {
                this.alertTracker[alertId] = currentStatus;
                if (currentStatus === 'Escalated') {
                    this.dispatchEvent(
                        new ShowToastEvent({
                            title: '🚨 Alert Escalated',
                            message: `Camera ${camId} was re-assigned and escalated.`,
                            variant: 'error'
                        })
                    );
                }
            }

            if (!seenCameras.has(camId)) {
                let camIndex = updatedCameras.findIndex(c => c.id === camId);

                if (camIndex !== -1) {
                    updatedCameras[camIndex].statusText = '🚨 THREAT DETECTED';
                    updatedCameras[camIndex].statusClass = 'status-label status-alert';
                    updatedCameras[camIndex].hasThreat = true;

                    if (alert.Status__c === 'Escalated') {
                        updatedCameras[camIndex].statusText = '🚨 ESCALATED';
                        updatedCameras[camIndex].statusClass = 'status-label status-escalated';
                        updatedCameras[camIndex].severity = 'high';
                    }

                    updatedCameras[camIndex].alertId = alertId;
                    updatedCameras[camIndex].status = alert.Status__c;
                    updatedCameras[camIndex].createdDate = alert.CreatedDate ? new Date(alert.CreatedDate).toLocaleString() : null;

                    updatedCameras[camIndex].videoUrl = alert.Video_ID__c
                ? `/sfc/servlet.shepherd/version/download/${alert.Video_ID__c}`
                : null;

                    // ✅ BUTTON CONTROL
                    updatedCameras[camIndex].showButtons =
                        
                        alert.Status__c !== 'Acknowledged';
                }

                seenCameras.add(camId);
            }
        });

        this.cameras = [...updatedCameras];
    }

    // 🚀 LOAD PATROL USERS
    loadPatrolUsers() {
        getPatrolUsers()
            .then(result => {
                this.patrolOptions = result.map(user => ({
                    label: user.Name,
                    value: user.Id
                }));
            });
    }

    // 🎯 CLICK ACKNOWLEDGE
    handleAcknowledge(event) {
        this.selectedAlertId = event.target.dataset.id;
        this.showModal = true;
    }

    // 🎯 SELECT PATROL
    handlePatrolChange(event) {
        this.selectedPatrolId = event.detail.value;
    }

    // 🚀 CONFIRM ASSIGNMENT
    confirmAssignment() {
        if (!this.selectedPatrolId) {
            this.showToast('Error', 'Please select a patrol', 'error');
            return;
        }

        assignAndAcknowledge({
            alertId: this.selectedAlertId,
            userId: this.selectedPatrolId
        })
        .then(() => {
            this.showModal = false;

            this.showToast('Success', 'Patrol Assigned & Acknowledged', 'success');

            this.fetchAlerts();
        })
        .catch(error => {
            console.error(error);
        });
    }

    // ❌ CLOSE MODAL
    closeModal() {
        this.showModal = false;
    }

    // 🎯 CAMERA CARD CLICK
    handleCameraCardClick(event) {
        const camId = event.currentTarget.dataset.id;
        if (camId) {
            this.selectedCameraId = camId;
        }
    }

    // 🔔 TOAST HELPER
    showToast(title, message, variant) {
        this.dispatchEvent(
            new ShowToastEvent({
                title,
                message,
                variant
            })
        );
    }

    connectedCallback() {
        this.fetchAlerts();
        this.loadPatrolUsers();
        this.timer = setInterval(() => {
            this.fetchAlerts();
        }, 5000);
    }

    disconnectedCallback() {
        if (this.timer) {
            clearInterval(this.timer);
            this.timer = null;
        }
    }
}