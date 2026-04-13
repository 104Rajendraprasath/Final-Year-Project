import { LightningElement, api, track, wire } from 'lwc';
import getLatestAlerts from '@salesforce/apex/SecurityDashboardController.getLatestAlerts';
import assignAndAcknowledge from '@salesforce/apex/SecurityDashboardController.assignAndAcknowledge';
import assignAlertToPatrol from '@salesforce/apex/SecurityDashboardController.assignAlertToPatrol';
import getPatrolUsers from '@salesforce/apex/SecurityDashboardController.getPatrolUsers';
import currentUserId from '@salesforce/user/Id';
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
            appName = pageRef.attributes?.appTarget?.toString?.() || pageRef.attributes?.appName?.toString?.() || pageRef.attributes?.appId?.toString?.() || pageRef.attributes?.apiName?.toString?.();

            // Sometimes the app context is exposed in state
            if (!appName) {
                appName = pageRef.state?.app?.toString?.() || pageRef.state?.c__appName?.toString?.() || pageRef.state?.c__appTarget?.toString?.() || pageRef.state?.c__appId?.toString?.() || pageRef.state?.c__app?.toString?.();
            }
        }

        const href = typeof window !== 'undefined' ? window.location.href.toString().toLowerCase() : '';
        const pageTitle = typeof document !== 'undefined' ? document.title.toString().toLowerCase() : '';
        const pageRefType = pageRef?.type?.toString?.().toLowerCase() || '';
        const nameText = (appName || '').toString().toLowerCase();

        this.isPatrolApp = !!(
            nameText.includes('patrol') ||
            href.includes('patrol') ||
            pageTitle.includes('patrol') ||
            pageRefType.includes('patrol')
        );

        console.log('Current Page Reference:', pageRef);
        console.log('Resolved App Name / URL:', appName || href || pageTitle || pageRefType);
        console.log('isPatrolApp:', this.isPatrolApp);
    }

    get showAcknowledgeButton() {
        if (this.appVariant) {
            return this.appVariant.toString().toLowerCase().includes('patrol');
        }
        return this.isPatrolApp;
    }

    get showAssignButton() {
        return !this.showAcknowledgeButton;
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
                    this.showToast(
                        '🚨 Alert Escalated',
                        `Camera ${camId} was escalated after no acknowledgement.`,
                        'error',
                        'sticky'
                    );
                } else if (currentStatus !== 'Acknowledged') {
                    this.showToast(
                        '🚨 New Alert',
                        `Camera ${camId} detected threat`,
                        'warning',
                        'pester'
                    );
                }
            } else if (statusChanged) {
                this.alertTracker[alertId] = currentStatus;
                if (currentStatus === 'Escalated') {
                    this.showToast(
                        '🚨 Alert Escalated',
                        `Camera ${camId} was re-assigned and escalated.`,
                        'error',
                        alertId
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
                    updatedCameras[camIndex].showButtons = alert.Status__c !== 'Acknowledged';
                    updatedCameras[camIndex].isPending = alert.Status__c === 'Pending';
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
        const alertId = event.currentTarget?.dataset?.id || event.target?.dataset?.id;
        if (!alertId) {
            this.showToast('Error', 'Unable to determine which alert to acknowledge.', 'error');
            return;
        }

        this.selectedAlertId = alertId;
        assignAndAcknowledge({
            alertId: this.selectedAlertId,
            userId: currentUserId
        })
        .then(() => {
            this.showToast('Success', 'Alert acknowledged and assigned to you.', 'success');
            this.fetchAlerts();
        })
        .catch(error => {
            console.error(error);
            this.showToast('Error', 'Unable to acknowledge alert.', 'error');
        });
    }

    // 🎯 CLICK ASSIGN
    handleAssign(event) {
        const alertId = event.currentTarget?.dataset?.id || event.target?.dataset?.id;
        if (!alertId) {
            this.showToast('Error', 'Unable to determine which alert to assign.', 'error');
            return;
        }

        this.selectedAlertId = alertId;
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

        assignAlertToPatrol({
            alertId: this.selectedAlertId,
            userId: this.selectedPatrolId,
            
        })
        .then(() => {
            this.showModal = false;
            this.selectedAlertId = null;
            this.selectedPatrolId = null;
            this.showToast('Success', 'Patrol assigned. Alert remains Pending until acknowledgement.', 'success', 'pester');
            this.fetchAlerts();
        })
        .catch(error => {
            console.error(error);
            this.showToast('Error', 'Unable to assign patrol to alert.', 'error', 'sticky');
        });
    }

    // ❌ CLOSE MODAL
    closeModal() {
        this.showModal = false;
        this.selectedAlertId = null;
        this.selectedPatrolId = null;
    }

    // 🎯 CAMERA CARD CLICK
    handleCameraCardClick(event) {
        const camId = event.currentTarget.dataset.id;
        if (camId) {
            this.selectedCameraId = camId;
        }
    }

    // 🔔 TOAST HELPER
    showToast(title, message, variant, mode = 'dismissable') {
        this.dispatchEvent(
            new ShowToastEvent({
                title,
                message,
                variant,
                mode
            })
        );

        // Custom notifications are not supported in this org's current Apex messaging API.
        // Keep the toast display only and trigger flows from record automation if needed.
    }

    connectedCallback() {
        this.fetchAlerts();
        this.loadPatrolUsers();
        this.timer = setInterval(() => {
            this.fetchAlerts();
        }, 30000);
    }

    disconnectedCallback() {
        if (this.timer) {
            clearInterval(this.timer);
            this.timer = null;
        }
    }
}