import { LightningElement, api, track } from 'lwc';
import getMyAlerts from '@salesforce/apex/SecurityDashboardController.getMyAlerts';
import updateAlertStatus from '@salesforce/apex/SecurityDashboardController.updateAlertStatus';
import { ShowToastEvent } from 'lightning/platformShowToastEvent';

export default class PatrolDashboard extends LightningElement {
    @api appVariant;
    @track alerts = [];
    @track error;
    timer;

    connectedCallback() {
        this.refreshAlerts();
        this.timer = window.setInterval(() => { this.refreshAlerts(); }, 5000);
    }

    disconnectedCallback() {
        if (this.timer) {
            clearInterval(this.timer);
            this.timer = null;
        }
    }

    refreshAlerts() {
        getMyAlerts()
            .then(result => {
                this.alerts = result.map(alert => ({
                    ...alert,
                    createdDateDisplay: alert.CreatedDate ? new Date(alert.CreatedDate).toLocaleString() : 'N/A',
                    videoUrl: alert.Video_ID__c ? `/sfc/servlet.shepherd/version/download/${alert.Video_ID__c}` : null,
                    statusClass: this.getStatusClass(alert.Status__c),
                    needsAck: alert.Status__c !== 'Acknowledged'
                }));
                this.error = undefined;
            })
            .catch(error => {
                this.error = error;
                this.alerts = [];
            });
    }

    handleAcknowledge(event) {
        const alertId = event.target.dataset.id;
        updateAlertStatus({ alertId, status: 'Acknowledged' })
            .then(() => {
                this.showToast('Acknowledged', 'The alert has been acknowledged successfully.', 'success');
                this.refreshAlerts();
            })
            .catch(error => {
                this.showToast('Error', 'Unable to acknowledge the alert.', 'error');
                console.error(error);
            });
    }

    get hasAlerts() {
        return this.alerts && this.alerts.length > 0;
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

    showToast(title, message, variant) {
        this.dispatchEvent(new ShowToastEvent({ title, message, variant }));
    }
}
