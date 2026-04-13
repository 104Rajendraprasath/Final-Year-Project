import { LightningElement, api, track } from 'lwc';
import getLatestAlerts from '@salesforce/apex/SecurityDashboardController.getLatestAlerts';
import { ShowToastEvent } from 'lightning/platformShowToastEvent';

export default class ControlRoomDashboard extends LightningElement {
    @api appVariant;
    @track alerts = [];
    @track alertTracker = {};
    @track error;
    timer;

    connectedCallback() {
        this.refreshAlerts();
        this.timer = window.setInterval(() => { this.refreshAlerts(); }, 30000);
    }

    disconnectedCallback() {
        if (this.timer) {
            clearInterval(this.timer);
            this.timer = null;
        }
    }

    refreshAlerts() {
        getLatestAlerts()
            .then(result => {
                this.processAlerts(result);
                this.error = undefined;
            })
            .catch(error => {
                this.error = error;
                this.alerts = [];
            });
    }

    processAlerts(result) {
        const alerts = result.map(alert => ({
            ...alert,
            createdDateDisplay: alert.CreatedDate ? new Date(alert.CreatedDate).toLocaleString() : 'N/A',
            videoUrl: alert.Video_ID__c ? `/sfc/servlet.shepherd/version/download/${alert.Video_ID__c}` : null,
            assignedName: alert.Assigned_To__r ? alert.Assigned_To__r.Name : 'Unassigned',
            statusClass: this.getStatusClass(alert.Status__c)
        }));

        alerts.forEach(alert => {
            const previousStatus = this.alertTracker[alert.Id];
            if (!previousStatus) {
                this.alertTracker[alert.Id] = alert.Status__c;
                if (alert.Status__c !== 'Acknowledged') {
                    this.dispatchToastForNewAlert(alert);
                }
            } else if (previousStatus !== alert.Status__c) {
                this.alertTracker[alert.Id] = alert.Status__c;
                if (alert.Status__c === 'Escalated') {
                    this.dispatchToastForStatusChange(alert, previousStatus);
                }
            }
        });

        this.alerts = alerts;
    }

    dispatchToastForNewAlert(alert) {
        this.showToast(
            `New alert on camera ${alert.Camera_ID__c}`,
            `Status: ${alert.Status__c} | Assigned to ${alert.assignedName}`,
            'warning',
            'pester'
        );
    }

    dispatchToastForStatusChange(alert, previousStatus) {
        if (alert.Status__c === 'Acknowledged') {
            this.showToast(
                'Alert acknowledged',
                `Alert ${alert.Camera_ID__c} was acknowledged by ${alert.assignedName}.`,
                'success',
                'dismissable'
            );
        } else if (alert.Status__c === 'Escalated') {
            this.showToast(
                'Alert escalated',
                `Alert ${alert.Camera_ID__c} was escalated and reassigned to ${alert.assignedName}.`,
                'error',
                'sticky'
            );
        } else {
            this.showToast(
                `Alert updated`,
                `Alert ${alert.Camera_ID__c} status changed to ${alert.Status__c}.`,
                'info'
            );
        }
    }

    showToast(title, message, variant, mode = 'dismissable') {
        this.dispatchEvent(new ShowToastEvent({
            title,
            message,
            variant,
            mode
        }));
    }

    getStatusClass(status) {
        switch (status) {
            case 'Escalated':
                return 'status-escalated';
            case 'Acknowledged':
                return 'status-acknowledged';
            case 'Investigating':
                return 'status-investigating';
            default:
                return 'status-pending';
        }
    }
}